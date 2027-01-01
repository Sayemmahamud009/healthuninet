"""Audit USG-10 / Samorita download before any training.
Run from healthuninet root:  python src\\audit_samorita.py
Looks in data\\samorita (change ROOT below if you extracted elsewhere).
Checks: folder counts, image sizes, exact duplicates (md5) across folders
(organ-wise vs patient-wise copies = leakage risk), and non-image files.
"""
import hashlib, os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/samorita")
IMG = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

print("audit_samorita v1")
if not ROOT.exists():
    print(f"NOT FOUND: {ROOT.resolve()}  -- extract the zip there first")
    raise SystemExit

files = [p for p in ROOT.rglob("*") if p.is_file()]
images = [p for p in files if p.suffix.lower() in IMG]
others = [p for p in files if p.suffix.lower() not in IMG]
print(f"total files: {len(files)} | images: {len(images)} | other: {len(others)}")
print("expected unique source images: 5,468 (more = duplicate copies in other folders)")

print("\n-- images per folder (relative) --")
per_folder = Counter(str(p.parent.relative_to(ROOT)) for p in images)
for folder, n in sorted(per_folder.items()):
    print(f"{n:6d}  {folder}")

print("\n-- other files (csv/txt/readme, first 30) --")
for p in others[:30]:
    print(p.relative_to(ROOT), p.stat().st_size)

print("\n-- duplicates by md5 --")
hashes = defaultdict(list)
for p in images:
    h = hashlib.md5(p.read_bytes()).hexdigest()
    hashes[h].append(str(p.relative_to(ROOT)))
dups = {h: v for h, v in hashes.items() if len(v) > 1}
print(f"unique images: {len(hashes)} | duplicated hashes: {len(dups)}")
for v in list(dups.values())[:10]:
    print("DUP:", " | ".join(v))

try:
    from PIL import Image
    sizes = Counter()
    modes = Counter()
    for p in images[:2000]:
        with Image.open(p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    print("\n-- sizes (first 2000) --", sizes.most_common(10))
    print("-- modes --", modes.most_common())
except Exception as e:
    print("PIL check skipped:", e)

print("\nDONE - screenshot this full output")
