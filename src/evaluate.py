"""P1 baseline / tuned evaluation for text-to-SQL.

Usage:
    # baseline (no adapter)
    python src/evaluate.py --out runs/baseline

    # tuned
    python src/evaluate.py --adapter runs/exp1/r16/adapter --out runs/exp1/r16/eval
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import unsloth  # before transformers/peft
from datasets import load_from_disk
from unsloth import FastLanguageModel


def clean_sql(text: str) -> str:
    """Pull the SQL out of a model response (fences / leading explanation)."""
    text = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.I | re.S)
    if m:
        text = m.group(1)
    m = re.search(r"(?is)\b(SELECT|WITH)\b.*", text)
    if m:
        text = m.group(0)
    text = re.sub(r"^\s*(sql|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip().rstrip(";").strip()


def normalize(sql: str) -> str:
    """Normalize SQL for comparison: lowercase, remove extra whitespace, and remove spaces around punctuation."""

    s = clean_sql(sql).lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),=<>+\-*/])\s*", r"\1", s)
    return s.strip()


def token_f1(pred: str, gold: str) -> float:
    """Compute token-level F1 score between predicted and gold SQL."""
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return 0.0
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="data/sql_test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    ds = load_from_disk(args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    FastLanguageModel.for_inference(model)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []

    for i, ex in enumerate(ds):
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        f"Table: {ex['context']}\n"
                        f"Question: {ex['question']}\n"
                        "Return only the SQL query."
                    ),
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text=[prompt], return_tensors="pt").to("cuda")
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        raw = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        pred = clean_sql(raw)
        gold = ex["answer"].strip().rstrip(";").strip()
        em = int(pred == gold)
        nem = int(normalize(pred) == normalize(gold))
        f1 = token_f1(pred, gold)

        records.append(
            {
                "question": ex["question"],
                "context": ex["context"],
                "gold": gold,
                "raw_output": raw,
                "pred": pred,
                "exact_match": em,
                "normalized_exact_match": nem,
                "f1": f1,
            }
        )
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(ds)} done")

    with open(out / "predictions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    n = len(records)
    metrics = {
        "model": args.model,
        "adapter": args.adapter,
        "split": args.split,
        "n": n,
        "exact_match": sum(r["exact_match"] for r in records) / n,
        "normalized_exact_match": sum(r["normalized_exact_match"] for r in records) / n,
        "f1": sum(r["f1"] for r in records) / n,
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
