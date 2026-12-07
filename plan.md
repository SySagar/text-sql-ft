# Plan — Text-to-SQL LoRA Fine-Tuning Lab

## Goal
Run one small fine-tuning experiment end to end on a laptop and prove it worked with a before/after score. Extend to rank comparison and structured extraction.

## Target setup
- 16 GB RAM, 4 GB NVIDIA GPU → QLoRA only; fallback free Colab T4 (16 GB).
- Model: Qwen3.5-0.8B (4-bit). Seq len 512–1024, batch 1, accumulation 8.
- Stack: WSL2 Ubuntu, venv, `unsloth` (brings transformers/peft/trl/bitsandbytes), `datasets`.

## Phases

### P0 — Setup & smoke test
- [ ] Verify `nvidia-smi`; create venv; install Unsloth + datasets.
- [ ] Run 50 rows / 20 steps to confirm the full loop works.
- **Exit:** one complete train→eval cycle with no errors.

### P1 — Experiment 1: text-to-SQL before/after
- [ ] Load ~1,000 train / 100 test rows from `b-mc2/sql-create-context` (fixed seed, frozen test).
- [ ] Baseline score base model; read 5 outputs.
- [ ] Format with chat template; attach LoRA (r=16, alpha=16); train 1–2 epochs @ 2e-4.
- [ ] Re-score tuned model on identical test rows; record wrong answers.
- **Exit:** baseline vs tuned exact-match + F1 reported; adapter saved.

### P2 — Experiment 2: rank comparison
- [ ] Train ranks 4, 8, 16, 32 with everything else fixed.
- [ ] Record test score, training time, peak VRAM per rank.
- **Exit:** comparison table; note whether larger rank helps.

### P3 — Experiment 3: structured extraction (portfolio piece)
- [ ] Build 300–500 labeled contract-clause → JSON examples; hold out 50.
- [ ] Fine-tune same model; score field-level F1.
- **Exit:** field-level F1 before/after.

### P4 — Export & write-up
- [ ] Save adapters; optionally merge and export GGUF for Ollama/llama.cpp.
- [ ] Write short report: setup, settings, before/after, wrong-answer notes, caveats (exact match is strict; LoRA changes behavior not facts).

## Starting settings
| Setting | Value |
| --- | --- |
| Rank / alpha | 16 / 16 |
| Learning rate | 2e-4 |
| Epochs | 1–2 |
| Max seq length | 512 |
| Batch / accumulation | 1 / 8 |
| Quantization | 4-bit |

## Per-run record
test score, train time, peak VRAM, rank, alpha, LR, epochs, seed, wrong-answer samples.

## Risks & mitigations
| Risk | Mitigation |
| --- | --- |
| Out of memory | Lower seq len, keep batch 1, smaller model/rank |
| Never stops talking | Fix chat template + EOS token |
| Score doesn't improve | Check data format → add data → raise epochs |
| Worse on new inputs | Overfitting: fewer epochs / lower LR |
| bitsandbytes on Windows | Use WSL2 or Colab |
| Dataset licensing | Check license before sharing models |

## Deliverables
- Baseline vs tuned metrics on the same test set.
- Saved LoRA adapter(s) + optional GGUF.
- Rank comparison table.
- Short report with caveats and next steps.
