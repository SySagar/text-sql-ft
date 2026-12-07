# LoRA Fine-Tuning: Beginner Learning Plan

Dec 7, 2026 · @Soumya Sagar

## Objectives

Run one small fine-tuning experiment end to end on a laptop, and prove it worked with a before/after score.

- Understand what LoRA and QLoRA do, and why they fit in 4 GB of VRAM.
- Fine-tune a small open-weights model (0.8B to 1.7B parameters) on one narrow text task, then try a voice-input (speech-to-text) version.
- Score the untrained model and the tuned model on the same unseen test set.
- Compare adapter ranks (4, 8, 16, 32) and see what changes.
- Save the adapter, and optionally export a GGUF file to run in Ollama or llama.cpp.

## My system and model choices

With 16 GB RAM and a 4 GB NVIDIA GPU, train in 4-bit (QLoRA) on models up to about 1.7B parameters; use free Colab for anything bigger.

| Resource | Spec | What it means |
| --- | --- | --- |
| RAM | 16 GB | Enough to load data and models; keep other apps closed |
| GPU | 4 GB NVIDIA | QLoRA only; short sequences (512 to 1024 tokens), batch size 1 |
| Fallback | Free Colab T4 (16 GB) | Use for 4B models or if local runs run out of memory |

| Model | Size | Fit on 4 GB | Notes |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.8B | Comfortable | Best first choice; Unsloth lists about 3 GB for 16-bit LoRA, less in 4-bit |


## Things to learn

Fine-tuning shows a pretrained model examples of your task; LoRA does this by training a tiny add-on (an adapter) while the original model stays frozen.

| Term | Plain meaning |
| --- | --- |
| Base model | The pretrained model you start from |
| LoRA | Train a small adapter (often under 1% of the model) instead of every weight |
| QLoRA | LoRA on a base model compressed to 4-bit, so it fits small GPUs |
| Rank (r) | How thin the adapter's two tables are. On a 1000 x 1000 weight table, r = 8 trains 16,000 numbers; r = 64 trains 128,000. Higher rank can learn more, but uses more memory and can overfit |
| Alpha | Scales the adapter's effect; a common start is alpha = r |
| Chat template | The exact text format the model expects for questions and answers; wrong format gives bad results |
| Train / test split | Most data trains the model; a slice it never sees measures the result |
| Epoch | One full pass over the training data; 1 to 3 is typical |
| Learning rate | Step size of each update; 2e-4 is a common LoRA start |
| Batch size + gradient accumulation | Batch 1 with accumulation 8 behaves like batch 8 but uses far less memory |
| Loss | How wrong the model is on the data; lower is better |
| Overfitting | The model memorizes training rows and does worse on new ones |
| Exact match / F1 | Scores: did the answer match exactly, or how much it overlaps with the correct one |
| GGUF | A file format for running the model in Ollama or llama.cpp |

Key limit: fine-tuning mainly changes format and behavior. It does not reliably add new facts.

## Experiment 1: text-to-SQL, before and after

Question: does LoRA make a small model write clean, correct SQL from an English question?

One example looks like this:

- Input: Table employees(name, department, salary). Who works in engineering and earns over 100000?
- Correct output: `SELECT name FROM employees WHERE department = 'engineering' AND salary > 100000`

Steps:

1. Load about 1,000 rows of `b-mc2/sql-create-context` for training and 100 different rows for testing (fixed random seed).
2. Load Qwen3.5-0.8B in 4-bit with Unsloth.
3. Run the untrained model on the 100 test questions; record exact-match score and read 5 outputs. Expect extra explanation or markdown fences.
4. Format training rows with the model's chat template.
5. Attach LoRA adapters and train with `SFTTrainer`.
6. Run the tuned model on the same 100 questions; record the score again.
7. Compare before and after, and keep a short list of wrong answers to study.

Starting settings (adjust one at a time):

| Setting | Start value |
| --- | --- |
| Rank / alpha | 16 / 16 |
| Learning rate | 2e-4 |
| Epochs | 1 to 2 |
| Max sequence length | 512 |
| Batch size / accumulation | 1 / 8 |
| Quantization | 4-bit |

Exact match is strict: a correct query written differently counts as wrong. Note this in your write-up.

## Experiments 2 to 4

**Experiment 2: rank comparison.** Train the same model on the same data with four ranks and see whether a bigger adapter helps. One public study found rank 8 only 0.20 F1 points behind rank 32.

| Rank | Trainable numbers on a 1000 x 1000 table | Record for each run |
| --- | --- | --- |
| 4 | 8,000 | Test score, training time, peak VRAM |
| 8 | 16,000 | Test score, training time, peak VRAM |
| 16 | 32,000 | Test score, training time, peak VRAM |
| 32 | 64,000 | Test score, training time, peak VRAM |

Keep everything else fixed: data, seed, learning rate, epochs.

**Experiment 3: structured extraction.** Teach the model to read a short contract clause and return JSON (parties, dates, clause type). Build 300 to 500 labeled examples yourself or from a public contract dataset, hold out 50, and score field-level F1. This is the most portfolio-worthy of the three.

**Experiment 4: voice input (speech to text).** Question: does LoRA make Whisper transcribe a voice, accent or language it currently gets wrong?

- Model: Whisper small (or base) in 8-bit. A public Whisper-medium LoRA example used rank 32 on the `q_proj` and `v_proj` layers.
- Data: Mozilla Common Voice clips, 200 to 500 for training and 100 to 300 held out. That public example trained on 200 clips and tested on 324. You can also record 50 sentences in your own voice.
- Metric: word error rate (WER) with `jiwer`, measured before and after on the same held-out clips. Lower is better.
- Extra installs: `jiwer`, `librosa`, `ffmpeg`.
- Optional pipeline: voice recording, then Whisper, then your tuned text-to-SQL model from Experiment 1, so you can speak a question and get SQL back.

**Optional: knowledge canary.** Train on the Jev history corpus (facts a model released before September 2026 should not know) and test on its held-out questions to see how much LoRA can and cannot teach.

## Dataset sources

Start with text-to-SQL; all of these live on Hugging Face (`huggingface.co/datasets`). Check each dataset's license before sharing a model.

| Dataset | Task | Use it for |
| --- | --- | --- |
| `b-mc2/sql-create-context` | English question to SQL | Experiment 1; used in a public TinyLlama LoRA example |

Other common beginner datasets (from memory, verify names on Hugging Face): `yahma/alpaca-cleaned` for general instruction tuning, `openai/gsm8k` for grade-school math, and CUAD for contract clauses.

Split rule: decide the test rows first, never train on them, and keep the same test rows across all runs.

## Tools and setup

Use WSL2 (Ubuntu) on Windows if you can; GPU libraries like bitsandbytes are easier there.

1. Install the current NVIDIA driver, then check `nvidia-smi` shows your GPU.
2. Create a Python virtual environment.
3. Install Unsloth (`pip install unsloth`), which brings in `transformers`, `peft`, `trl` and `bitsandbytes`; also install `datasets`.
4. Run a tiny test first: 50 rows, 20 steps, to confirm the whole loop works.

Common problems:

| Problem | Fix |
| --- | --- |
| Out of memory | Lower max sequence length, keep batch size 1, use a smaller model or lower rank |
| Model never stops talking | Check the chat template and end-of-sequence token |
| Score does not improve | Check data format first, then add data, then raise epochs |
| Tuned model worse on new inputs | Overfitting: fewer epochs or lower learning rate |
| bitsandbytes errors on Windows | Move to WSL2 or Colab |

## Sources

Search results consulted on 2026-12-07 (not independently verified):

- [Unsloth Qwen3.5 fine-tuning guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md)
- [TinyLlama text-to-SQL LoRA adapter](https://huggingface.co/AkshAIML/tinyllama-sql-lora-adapter)
- [LoRA fine-tuning 270M to 8B models for merchant extraction](https://arxiv.org/html/2606.08051)
- [QLoRA on 4 GB VRAM, Qwen2-1.5B](https://arxiv.org/pdf/2412.17548)
- [Qwen3-4B LoRA on a 4 GB GPU](https://huggingface.co/primeyyy/Qwen-PRIME-4B-AI)
