# Text-to-SQL LoRA Fine-Tuning Lab

A laptop-scale experiment that fine-tunes a small open-weights model with QLoRA on one narrow task — turning an English question plus a table schema into a SQL query — and proves improvement with a before/after score on a frozen test set.

## Results

Base model: `Qwen/Qwen3.5-0.8B` · 1 epoch · seq len 512 · batch 1 × grad accum 8 · LR 2e-4 · 100 held-out rows.

For complete picture - go through [runs](https://github.com/SySagar/text-sql-ft/tree/master/runs)

| Metric | Baseline | Tuned (r=16) |
| --- | ---: | ---: |
| F1 | 0.5024 | **0.9006** |
| Exact match | 0.00 | **0.37** |
| Normalized exact match | 0.00 | **0.57** |
| `SELECT *` answers | 47 / 100 | **0 / 100** |

Rank sweep (everything else fixed):

| Rank | Trainable params | F1 | Exact match | Peak VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 270K | 0.8853 | 0.27 | 2027 MiB |
| 8 | 541K | 0.8827 | 0.28 | 2082 MiB |
| 16 | 1.08M | **0.9019** | 0.38 | 2127 MiB |
| 32 | 2.16M | 0.9007 | **0.44** | 2139 MiB |

F1 is nearly flat across ranks; exact match improves modestly with rank. One epoch already delivers the bulk of the gain. Single seed, so differences under ~0.02 F1 are noise.

## What it is trained on

- **Dataset:** [`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) — schema + question → SQL.
- **Split:** 1,000 train / 100 test rows, shuffled with `seed=42`; test rows are frozen and identical across every run.
- **Per example:** `context` (`CREATE TABLE ...`), `question`, `answer` (gold SQL). Median combined length ≈ 200 characters.
- **Formatting:** rows rendered through the model's chat template as a user turn (`Table: ...`, `Question: ...`, `Return only the SQL query.`) and an assistant turn (gold SQL).
- **No new facts:** LoRA changes format and behavior, not the model's knowledge.

Baseline failure modes on all 100 test rows: 47 used `SELECT *`, 81 used single quotes instead of double quotes, invented filters, copied numbers out of table names (`table_name_61` → `game = 61`), missed `MIN`/`SUM`, and confused columns with values. Training removed all `SELECT *` answers; remaining misses are mainly joins, subqueries, and odd phrasing.

## Setup

Requires Python, a CUDA GPU (~4 GB VRAM is enough), and `nvidia-smi`.

### Tested on

| Component | Spec |
| --- | --- |
| Machine | Laptop(Windows), WSL2 Ubuntu (project on the Linux filesystem, not `/mnt/c`) |
| RAM | 16 GB |
| GPU | NVIDIA RTX 3050 , 4 GB VRAM (4.29 GB reported), compute capability 8.6 |
| Driver stack | CUDA 13.0 (`torch 2.14.1+cu130`) |
| Python | 3.14.4 |
| Key packages | unsloth 2026.12.3 · transformers 5.17.0 · trl 1.15.0 · peft 0.22.0 · bitsandbytes 0.50.2 · datasets 4.8.5 |

The 4 GB card is enough because training uses 4-bit QLoRA, batch size 1, and 512-token sequences. Peak VRAM across the rank sweep was ~2.0–2.1 GiB. On Windows, use WSL2 — `bitsandbytes` is much easier there; a free Colab T4 (16 GB) is the fallback for larger models.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install unsloth datasets
```

`unsloth` pulls in `transformers`, `peft`, `trl`, and `bitsandbytes`.

## Usage

```bash
# 1. Freeze the split (data/sql_train, data/sql_test)
python src/prepare_data.py

# 2. Baseline (no adapter)
python src/evaluate.py --out runs/baseline --limit 100

# 3. Train a LoRA adapter
python src/train.py --rank 16 --alpha 16 --epochs 1 --out runs/exp1/r16

# Optional: log GPU usage while training to <out>/gpu.csv
bash src/train_with_gpu_log.sh runs/exp2/r16 --rank 16 --alpha 16 --epochs 1

# 4. Evaluate the tuned model on the same test rows
python src/evaluate.py --adapter runs/exp1/r16/adapter --out runs/exp1/r16/eval
```

Each eval writes `metrics.json` and `predictions.jsonl` (question, context, gold, raw output, prediction, scores). A 50-row / 20-step end-to-end check lives in `smoke_test.py`.

## Config

| Setting | Value |
| --- | --- |
| Method | 4-bit QLoRA (NF4) via Unsloth + PEFT |
| LoRA targets | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Rank / alpha | 16 / 16 default (swept 4–32) |
| Learning rate | 2e-4 |
| Epochs | 1 |
| Max seq length | 512 |
| Batch / accumulation | 1 / 8 |
| Seed | 42 |

## Layout

```
src/prepare_data.py        # download + frozen split
src/train.py               # QLoRA SFT training, saves adapter only
src/evaluate.py            # exact match / F1, baseline and tuned
src/train_with_gpu_log.sh  # training + peak VRAM sampling
smoke_test.py              # 50-row / 20-step pipeline check
data/                      # cached splits
runs/<experiment>/<rank>/  # adapter/, eval/metrics.json, eval/predictions.jsonl
```

## Notes

- Exact match is strict: semantically correct SQL written differently still scores 0, hence reporting F1 and normalized exact match alongside it.
- `Qwen3.5-0.8B` uses a multimodal processor; always call it as `tokenizer(text=[prompt], ...)` or the prompt is treated as an image.
- Artifacts are adapter-only; merging to GGUF for Ollama/llama.cpp is an optional export step.
