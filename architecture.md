# Architecture — Text-to-SQL LoRA Fine-Tuning Lab

## Purpose
A single-laptop experiment harness that fine-tunes a small open-weights model with LoRA/QLoRA on one narrow task, then proves improvement with a before/after score on an untouched test set.

## System context
```
ref.md (experiment spec)
  │
  ├─ Data prep ──► fixed train/test split (seed locked)
  │
  ├─ Baseline eval (base model, no adapter) ──► metrics + samples
  │
  ├─ Training (4-bit QLoRA + LoRA adapter + SFTTrainer)
  │
  ├─ Tuned eval (same test rows) ──► metrics + samples
  │
  ├─ Artifacts: adapter, metrics.json, predictions.jsonl
  │
  └─ Optional: merge → GGUF → Ollama/llama.cpp
```

## Components
| Component | Responsibility |
| --- | --- |
| Experiment config | One file per run: model, rank, alpha, LR, epochs, seq len, batch, accumulation, quantization |
| Data module | Load HF dataset, build prompt with chat template, lock split + seed |
| Model loader | Load Qwen3.5-0.8B in 4-bit (bitsandbytes NF4); attach LoRA adapters |
| Trainer | TRL `SFTTrainer` + PEFT; batch 1 + grad accumulation 8 |
| Evaluator | Baseline and tuned scoring on identical test rows |
| Artifact store | Save adapter only; optional merged/GGUF export |

## Data flow
1. Pull `b-mc2/sql-create-context`.
2. Take ~1,000 train / 100 test rows; decide test rows first and freeze them.
3. Render each row through the model's **chat template** → tokens.
4. Baseline run → record score + read 5 outputs.
5. Train adapter → tuned run on same test set.
6. Persist adapter + metrics + wrong-answer samples per run.

## Key design decisions
- **QLoRA only** on 4 GB VRAM: 4-bit NF4 base, batch 1, grad accumulation 8, seq len 512–1024.
- **LoRA targets**: default `q_proj`/`v_proj`; expand to all linear layers only if memory allows.
- **Rank sweep** varies rank only; data, seed, LR, epochs stay fixed.
- **Reproducibility**: fixed seed and identical test rows across every run.
- **Scoring**: exact match is strict (different-but-correct SQL counts wrong) → report exact match + F1.
- **Adapter-only artifacts**; merging/GGUF is an optional export step.

## Suggested layout
```
text-sql-ft/
  ref.md  architecture.md  plan.md
  configs/            # one YAML per experiment/rank
  data/               # cached splits (test split frozen)
  src/
    data.py           # load + chat template + split
    model.py          # 4-bit load + LoRA attach
    train.py          # SFTTrainer loop
    eval.py           # exact match / F1
    export.py         # merge + GGUF
  runs/<experiment>/<rank>/
    adapter/  metrics.json  predictions.jsonl
```

## Important terminology
| Term | Meaning |
| --- | --- |
| Base model | Pretrained model you start from; weights stay frozen |
| LoRA | Trains a tiny low-rank adapter (<1% of weights) instead of all weights |
| QLoRA | LoRA on a 4-bit-compressed base, so it fits small GPUs |
| Rank (r) | Adapter width; on a 1000×1000 layer, r=8 trains 16k numbers, r=64 trains 128k |
| Alpha | Scales adapter effect; common start alpha = r |
| Chat template | Exact text format the model expects for Q/A; wrong format = bad results |
| SFTTrainer | TRL supervised fine-tuning trainer |
| PEFT | Library that injects/trains LoRA adapters |
| bitsandbytes / NF4 | 4-bit quantization backend/format enabling QLoRA |
| Gradient accumulation | Simulates larger batch with less memory (batch 1 × accum 8 ≈ batch 8) |
| Epoch | One full pass over training data (1–3 typical) |
| Learning rate | Update step size; 2e-4 common for LoRA |
| Loss | Training error; lower is better |
| Overfitting | Memorizing train rows, worse on new inputs |
| Held-out / test split | Data never trained on, used to measure real improvement |
| Exact match / F1 | Strict correctness / overlap-based score |
| GGUF | File format for Ollama / llama.cpp |

## Non-goals
- Teaching new facts (LoRA mainly changes format/behavior).
- Local training above ~1.7B params (use free Colab T4 / 16 GB).
- Production serving or large-scale data pipelines.
