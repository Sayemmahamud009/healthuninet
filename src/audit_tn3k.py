"""Audit TN3K thyroid dataset, build metadata and splits. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/audit_tn3k.py

Reads:  data/tn3k/datasets/tn3k/{trainval-image,trainval-mask,test-image,
        test-mask,label4trainval.csv,label4test.csv}
Writes: data/tn3k_train.csv, data/tn3k_val.csv, data/tn3k_test.csv

The official TN3K test set is kept untouched as our test set.
Trainval is split 85/15 into train/val (stratified, seed 42).
Labels: 0 = benign, 1 = malignant (per the TN3K authors).
"""

import hashlib
import os

import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.join("data", "tn3k", "datasets", "tn3k")
SEED = 42


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(name):
    img_dir = os.path.join(BASE, f"{name}-image")
    mask_dir = os.path.join(BASE, f"{name}-mask")
    # label files have no header row; first row is data
    labels = pd.read_csv(os.path.join(BASE, f"label4{name}.csv"), header=None)
    print(f"\n{name}: label file columns {list(labels.columns)}")
    print(labels.head(5).to_string(index=False))

    id_col, label_col = labels.columns[0], labels.columns[1]
    images = sorted(os.listdir(img_dir))
    masks = set(os.listdir(mask_dir))
    print(f"{name}: {len(images)} images, {len(masks)} masks, {len(labels)} label rows")

    label_map = {}
    for _, row in labels.iterrows():
        key = str(row[id_col])
        label_map[key] = int(row[label_col])
        label_map[os.path.splitext(key)[0]] = int(row[label_col])

    rows, missing_label = [], 0
    for img in images:
        stem = os.path.splitext(img)[0]
        lab = label_map.get(img, label_map.get(stem))
        if lab is None:
            missing_label += 1
            continue
        mask_name = img if img in masks else ""
        rows.append(
            {
                "image_path": os.path.join(img_dir, img).replace("\\", "/"),
                "mask_path": os.path.join(mask_dir, mask_name).replace("\\", "/")
                if mask_name
                else "",
                "organ": "thyroid",
                "label": "malignant" if lab == 1 else "benign",
                "hash": file_hash(os.path.join(img_dir, img)),
            }
        )
    df = pd.DataFrame(rows)
    print(f"{name}: {len(df)} usable, {missing_label} without label, "
          f"{(df['mask_path'] != '').sum()} with mask")
    print(df["label"].value_counts().to_string())
    return df


def main():
    print("audit_tn3k v1")
    trainval = load_split("trainval")
    test = load_split("test")

    # duplicate check within and across splits
    all_df = pd.concat([trainval, test], ignore_index=True)
    dup_hashes = all_df[all_df.duplicated("hash", keep=False)]["hash"].unique()
    print(f"\nduplicate image hashes (anywhere): {len(dup_hashes)}")
    cross = set(trainval["hash"]) & set(test["hash"])
    print(f"images appearing in BOTH trainval and test: {len(cross)}")
    if cross:
        trainval = trainval[~trainval["hash"].isin(cross)]
        print(f"removed those from trainval; trainval now {len(trainval)}")
    trainval = trainval[~trainval.duplicated("hash", keep=False)]
    print(f"trainval after duplicate removal: {len(trainval)}")

    train, val = train_test_split(
        trainval, test_size=0.15, stratify=trainval["label"], random_state=SEED
    )
    for name, part in [("train", train), ("val", val), ("test", test)]:
        out = os.path.join("data", f"tn3k_{name}.csv")
        part.to_csv(out, index=False)
        print(f"{name}: {len(part)} {part['label'].value_counts().to_dict()} -> {out}")


if __name__ == "__main__":
    main()
