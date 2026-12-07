# Results — Text-to-SQL LoRA

All numbers below come from the committed run artifacts (`runs/**/metrics.json`, `runs/**/predictions.jsonl`, `runs/**/gpu.csv`). Test set is the same frozen 100 rows (`data/sql_test`, `seed=42`) for every run.

Model: `Qwen/Qwen3.5-0.8B` in 4-bit · 1 epoch · seq len 512 · batch 1 × grad accum 8 · LR 2e-4.

## P1 — Baseline vs tuned

| Metric | Baseline (no adapter) | Tuned (exp1, r=16) | Δ |
| --- | ---: | ---: | ---: |
| F1 | 0.5024 | **0.9006** | +0.3982 |
| Exact match | 0.0000 | **0.3700** | +0.3700 |
| Normalized exact match | 0.0000 | **0.5700** | +0.5700 |
| `SELECT *` answers | 47 / 100 | **0 / 100** | −47 |
| Single-quoted SQL | 81 / 100 | **1 / 100** | −80 |
| Avg. words per prediction | 11.6 | 10.2 | −1.4 |

![Baseline vs tuned](charts/baseline_vs_tuned.svg)

Training details for exp1 r=16: 125 optimizer steps, 1,000 rows, 0.13% trainable parameters, ~7.5 min, average train loss 1.298.

## Behavior change

The base model already knows SQL syntax — 100/100 outputs started with `SELECT` and none used markdown fences — but it consistently rescales the task: `SELECT *` instead of the requested column, single quotes, invented filters, and numbers copied from table names (`table_name_61` → `game = 61`). After one epoch those patterns are essentially gone; remaining misses are mainly joins, subqueries, and unusual phrasing.

| Check | Baseline | Tuned r=16 |
| --- | ---: | ---: |
| Valid-looking SQL | 100 / 100 | 100 / 100 |
| Markdown fences | 0 | 0 |
| `SELECT *` | 47 | 0 |
| Used double quotes (gold style) | 0 | 83 |

## F1 distribution

![F1 distribution](charts/f1_distribution.svg)

| F1 bucket | Baseline | r=4 | r=8 | r=16 | r=32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.0–0.2 | 1 | 1 | 1 | 0 | 1 |
| 0.2–0.4 | 24 | 3 | 1 | 2 | 1 |
| 0.4–0.6 | 44 | 3 | 5 | 4 | 5 |
| 0.6–0.8 | 29 | 16 | 16 | 16 | 12 |
| 0.8–1.0 | 2 | 77 | 77 | 78 | 81 |

## P2 — Rank comparison

Same data, seed, epochs, LR, and sequence length; only rank/alpha change. Peak VRAM and utilization are from `gpu.csv`, sampled every 2 s with `nvidia-smi` (RTX 3050 Laptop, 4096 MiB).

| Rank | Trainable params | F1 | Exact match | Norm. EM | Peak VRAM | Avg GPU util | Train time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 270K | 0.8853 | 0.27 | 0.54 | 2027 MiB | 22.0% | 534.6 s |
| 8 | 541K | 0.8827 | 0.28 | 0.53 | 2082 MiB | 25.8% | 554.7 s |
| 16 | 1.08M | **0.9019** | 0.38 | 0.58 | 2127 MiB | 30.8% | 468.5 s |
| 32 | 2.16M | 0.9007 | **0.44** | **0.60** | 2139 MiB | 29.3% | 560.7 s |

![Rank scores](charts/rank_scores.svg)

![Peak VRAM vs rank](charts/rank_vram.svg)

Takeaways:

- F1 is nearly flat from r=4 to r=32 (spread ≈ 0.019). With one seed, differences under ~0.02 F1 are noise.
- Exact match rises monotonically-ish with rank (0.27 → 0.44), so the larger adapter more often reproduces the exact gold query, even when token overlap barely moves.
- The whole sweep fits in ~2.0–2.1 GiB of 4 GiB VRAM. r=32 costs only ~112 MiB more than r=4.
- r=16 is the best F1 point; r=32 wins exact match. Neither is a decisive win at this scale.


## Run index

| Path | What it contains |
| --- | --- |
| `runs/baseline/` | Base model eval: `metrics.json`, `predictions.jsonl` |
| `runs/smoke/adapter/` | 50-row / 20-step pipeline check adapter |
| `runs/exp1/r16/` | P1 tuned adapter + eval (F1 0.9006) |
| `runs/exp2/r{4,8,16,32}/` | Rank sweep adapters, evals, `gpu.csv` |
| `runs/charts/` | Generated SVG charts used above |


## Caveats

- Exact match is strict: semantically equivalent SQL written differently scores 0. Normalized EM and F1 are reported alongside it.
- Single seed per configuration — treat sub-0.02 F1 differences as noise.
- exp1 r=16 and exp2 r=16 share settings but are separate runs; their metrics differ slightly (0.9006 vs 0.9019 F1), which is itself a useful estimate of run-to-run variance.
