"""P1 LoRA training for text-to-SQL.

Usage:
    python src/train.py --rank 16 --alpha 16 --epochs 1 --out runs/exp1/r16
"""

import argparse

import unsloth  # before transformers/trl/peft
from datasets import load_from_disk
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--train", default="data/sql_train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=512)
    args = ap.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    ds = load_from_disk(args.train)

    def format_row(ex):
        messages = [
            {
                "role": "user",
                "content": (
                    f"Table: {ex['context']}\n"
                    f"Question: {ex['question']}\n"
                    "Return only the SQL query."
                ),
            },
            {"role": "assistant", "content": ex["answer"]},
        ]
        return {
            "text": tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        }

    ds = ds.map(format_row, remove_columns=ds.column_names)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            max_length=args.max_seq_len,
            logging_steps=5,
            output_dir=args.out,
            dataset_text_field="text",
            dataset_num_proc=1,
            report_to="none",
            save_strategy="no",
        ),
    )
    trainer.train()

    model.save_pretrained(f"{args.out}/adapter")
    tokenizer.save_pretrained(f"{args.out}/adapter")
    print(f"adapter saved to {args.out}/adapter")
    print(f"train_loss: {trainer.state.log_history[-1].get('train_loss')}")


if __name__ == "__main__":
    main()
