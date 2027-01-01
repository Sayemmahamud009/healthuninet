"""Audit the BUSI dataset: count images/masks, find duplicates, build metadata.csv.

Run from the project root (healthuninet/) with the venv activated:
    python src/audit_busi.py

Reads:  data/busi/Dataset_BUSI_with_GT/{benign,malignant,normal}/
Writes: data/busi_metadata.csv
"""

import hashlib
import os

import pandas as pd

BASE = os.path.join("data", "busi", "Dataset_BUSI_with_GT")
CLASSES = ["benign", "malignant", "normal"]


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = []
    for cls in CLASSES:
        folder = os.path.join(BASE, cls)
        files = sorted(os.listdir(folder))
        images = [f for f in files if "_mask" not in f]
        masks = [f for f in files if "_mask" in f]
        print(f"{cls}: {len(images)} images, {len(masks)} masks")

        for img in images:
            stem = os.path.splitext(img)[0]
            mask_name = stem + "_mask.png"
            mask_path = os.path.join(folder, mask_name)
            extra_mask = os.path.join(folder, stem + "_mask_1.png")
            rows.append(
                {
                    "image_path": os.path.join(folder, img).replace("\\", "/"),
                    "mask_path": mask_path.replace("\\", "/") if os.path.exists(mask_path) else "",
                    "has_extra_mask": os.path.exists(extra_mask),
                    "organ": "breast",
                    "label": cls,
                    "hash": file_hash(os.path.join(folder, img)),
                }
            )

    df = pd.DataFrame(rows)
    print(f"\nTotal images: {len(df)}")
    print(f"Images with a mask: {(df['mask_path'] != '').sum()}")
    print(f"Images with an extra second mask (_mask_1): {df['has_extra_mask'].sum()}")

    dupes = df[df.duplicated("hash", keep=False)].sort_values("hash")
    print(f"Exact duplicate images (same file content): {len(dupes)}")
    if len(dupes):
        print(dupes[["image_path", "label"]].to_string(index=False))

    # Drop every copy of a duplicated image: the BUSI duplicate pair carries
    # two different labels (benign vs malignant), so neither copy is trustworthy.
    df = df[~df.duplicated("hash", keep=False)]
    print(f"After removing all copies of duplicated images: {len(df)} images")

    out = os.path.join("data", "busi_metadata.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
