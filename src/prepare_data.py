"""P1 step 1: freeze a reproducible text-to-SQL split.

Creates:
    data/sql_train  (~1,000 rows)
    data/sql_test   (100 rows, never trained on)
"""

from datasets import load_dataset

SEED = 42
N_TEST = 100
N_TRAIN = 1000


def main():
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    ds = ds.shuffle(seed=SEED) # to generate same reproducible train/test split for consistency across runs

    test = ds.select(range(N_TEST))
    train = ds.select(range(N_TEST, N_TEST + N_TRAIN))

    train.save_to_disk("data/sql_train")
    test.save_to_disk("data/sql_test")

    lens = [len(r["context"]) + len(r["question"]) + len(r["answer"]) for r in ds]
    lens.sort()
    print(f"train rows: {len(train)}")
    print(f"test rows:  {len(test)}")
    print("\nsample test row:")
    print(test[0])


if __name__ == "__main__":
    main()
