"""Split BUSI metadata into stratified train/val/test sets (70/15/15).

Run from the project root (healthuninet/) with the venv activated, after
audit_busi.py has created data/busi_metadata.csv:
    python src/split_busi.py

Writes: data/busi_train.csv, data/busi_val.csv, data/busi_test.csv
The random seed is fixed (42) so the split is reproducible for the thesis.
"""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def main():
    df = pd.read_csv(os.path.join("data", "busi_metadata.csv"))
    print(f"Total images: {len(df)}")

    train, rest = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest["label"], random_state=SEED
    )

    for name, part in [("train", train), ("val", val), ("test", test)]:
        out = os.path.join("data", f"busi_{name}.csv")
        part.to_csv(out, index=False)
        counts = part["label"].value_counts().to_dict()
        print(f"{name}: {len(part)} images {counts} -> {out}")

    # Sanity check: no image may appear in two splits.
    paths = [set(p["image_path"]) for p in (train, val, test)]
    overlap = (paths[0] & paths[1]) | (paths[0] & paths[2]) | (paths[1] & paths[2])
    print(f"Overlap between splits: {len(overlap)} (must be 0)")


if __name__ == "__main__":
    main()
