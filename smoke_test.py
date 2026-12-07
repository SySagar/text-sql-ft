"""P0 smoke test: prove the full QLoRA loop works (50 rows, 20 steps).

Flow: dataset -> chat template -> 4-bit load -> LoRA attach -> train -> generate.
Run from the project root with the venv active:
    .venv/bin/python smoke_test.py
"""

import unsloth 

from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
MAX_SEQ_LEN = 512
OUT_DIR = "runs/smoke"


def main():
    print(f"== loading {MODEL_NAME} in 4-bit ==")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    print("== attaching LoRA (r=16, alpha=16) ==")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    print("== loading 50 dataset rows ==")
    raw = load_dataset("b-mc2/sql-create-context", split="train[:50]")

    def format_row(ex):
        messages = [
            {
                "role": "user",
                "content": f"Table: {ex['context']}\nQuestion: {ex['question']}",
            },
            {"role": "assistant", "content": ex["answer"]},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    ds = raw.map(format_row, remove_columns=raw.column_names)
    print(f"   rows: {len(ds)}")
    print(f"   sample head: {ds[0]['text'][:200]!r}")

    print("== training 20 steps ==")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            max_steps=20,
            learning_rate=2e-4,
            max_length=MAX_SEQ_LEN,
            logging_steps=1,
            output_dir=OUT_DIR,
            dataset_text_field="text",
            report_to="none",
            save_strategy="no",
        ),
    )
    trainer.train()

    print("== saving adapter ==")
    model.save_pretrained(f"{OUT_DIR}/adapter")
    tokenizer.save_pretrained(f"{OUT_DIR}/adapter")

    print("== generation check (one test question) ==")
    FastLanguageModel.for_inference(model)
    ex = raw[0]
    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": f"Table: {ex['context']}\nQuestion: {ex['question']}",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text=[prompt], return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("prompt:", prompt[:200])
    print("expected:", ex["answer"])
    print("output:", decoded)

    print("== SMOKE TEST PASSED ==")


if __name__ == "__main__":
    main()
