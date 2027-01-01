"""Explore/audit the Bangladeshi NAFLD dataset. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/audit_liver_bd.py

Walks data/liver_bd and prints folder structure, file counts by
extension and by folder, and the head of any CSV/Excel files.
"""

import os
from collections import Counter

import pandas as pd

BASE = os.path.join("data", "liver_bd")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    print("audit_liver_bd v1")
    ext_counts = Counter()
    folder_img_counts = Counter()
    tables = []
    total = 0
    for root, dirs, files in os.walk(BASE):
        rel = os.path.relpath(root, BASE)
        for f in files:
            total += 1
            ext = os.path.splitext(f)[1].lower()
            ext_counts[ext] += 1
            if ext in IMG_EXTS:
                folder_img_counts[rel] += 1
            if ext in (".csv", ".xlsx", ".xls"):
                tables.append(os.path.join(root, f))
    print(f"total files: {total}")
    print("by extension:", dict(ext_counts))
    print("\nimages by folder:")
    for folder, n in sorted(folder_img_counts.items()):
        print(f"  {n:6d}  {folder}")
    for t in tables:
        print(f"\ntable: {t}")
        try:
            df = pd.read_csv(t) if t.lower().endswith(".csv") else pd.read_excel(t)
            print(f"  shape {df.shape}, columns {list(df.columns)}")
            print(df.head(5).to_string(index=False))
            for col in df.columns:
                if df[col].nunique() <= 10:
                    print(f"  {col}: {df[col].value_counts(dropna=False).to_dict()}")
        except Exception as e:
            print(f"  could not read: {e}")


if __name__ == "__main__":
    main()
