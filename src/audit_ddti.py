"""Audit the DDTI thyroid dataset and build metadata. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/audit_ddti.py

Reads:  data/ddti/DDTI dataset/DDTI/1_or_data/{image,mask,category.csv}
Writes: data/ddti_metadata.csv
"""

import hashlib
import os

import pandas as pd

BASE = os.path.join("data", "ddti", "DDTI dataset", "DDTI", "1_or_data")


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("audit_ddti v1")
    image_dir = os.path.join(BASE, "image")
    mask_dir = os.path.join(BASE, "mask")
    images = sorted(os.listdir(image_dir))
    masks = sorted(os.listdir(mask_dir))
    print(f"images: {len(images)}  masks: {len(masks)}")
    print("first images:", images[:5])
    print("first masks:", masks[:5])

    cat = pd.read_csv(os.path.join(BASE, "category.csv"))
    print("\ncategory.csv columns:", list(cat.columns))
    print(cat.head(10).to_string(index=False))
    for col in cat.columns:
        if cat[col].nunique() <= 10:
            print(f"\n{col} value counts:")
            print(cat[col].value_counts(dropna=False).to_string())

    mask_set = set(masks)
    rows = []
    for img in images:
        stem = os.path.splitext(img)[0]
        # try common mask naming patterns
        candidates = [img, stem + ".png", stem + "_mask.png", stem + ".jpg"]
        mask_name = next((c for c in candidates if c in mask_set), "")
        rows.append(
            {
                "image_path": os.path.join(image_dir, img).replace("\\", "/"),
                "mask_path": os.path.join(mask_dir, mask_name).replace("\\", "/")
                if mask_name
                else "",
                "organ": "thyroid",
                "hash": file_hash(os.path.join(image_dir, img)),
            }
        )
    df = pd.DataFrame(rows)
    print(f"\nimages with matched mask: {(df['mask_path'] != '').sum()} / {len(df)}")

    dupes = df[df.duplicated("hash", keep=False)]
    print(f"exact duplicate images: {len(dupes)}")
    if len(dupes):
        print(dupes[["image_path"]].to_string(index=False))
    df = df[~df.duplicated("hash", keep=False)]
    print(f"after removing all copies of duplicates: {len(df)}")

    out = os.path.join("data", "ddti_metadata.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out} (labels will be merged from category.csv next)")


if __name__ == "__main__":
    main()
