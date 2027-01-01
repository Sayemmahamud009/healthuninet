# audit_uri v1 - URI-CADS kidney dataset audit (run after download + extract)
# Checks: file/folder counts, annotation files, image sizes, mask-like files,
# label keywords in paths, exact-duplicate images. Prints a compact report.
import os, collections, hashlib, json

ROOT = "data/kidney_uri"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ANN_EXT = {".csv", ".tsv", ".json", ".txt", ".xlsx", ".xml", ".mat"}
KEYWORDS = ["healthy", "normal", "pathological", "abnormal", "cyst",
            "lithiasis", "stone", "hydronephrosis", "angiomyolipoma",
            "mask", "segmentation", "annotation"]

print("audit_uri v1")
print("root:", ROOT, "exists:", os.path.isdir(ROOT))
if not os.path.isdir(ROOT):
    raise SystemExit("Folder nai - age mkdir data\\kidney_uri kore zip extract koro.")

ext = collections.Counter()
folders = collections.Counter()
images, anns = [], []
for dp, dn, fn in os.walk(ROOT):
    rel = os.path.relpath(dp, ROOT)
    depth = 0 if rel == "." else rel.count(os.sep) + 1
    if depth <= 3 and fn:
        folders[rel] = len(fn)
    for f in fn:
        e = os.path.splitext(f)[1].lower()
        ext[e] += 1
        p = os.path.join(dp, f)
        if e in IMG_EXT:
            images.append(p)
        elif e in ANN_EXT:
            anns.append(p)

print("\ntotal files:", sum(ext.values()))
print("extensions:", dict(ext.most_common(12)))
print("\nfolders (depth<=3):")
for k, v in sorted(folders.items())[:25]:
    print(" ", k, "->", v, "files")

zips = [os.path.join(dp, f) for dp, dn, fn in os.walk(ROOT)
        for f in fn if f.lower().endswith(".zip")]
for z in zips:
    print("\nZIP still inside:", z, round(os.path.getsize(z) / 1e9, 2), "GB",
          "(full URI-CADS zip ~2.2 GB; chhoto hole download incomplete)")

print("\nimages:", len(images), "(expected ~1985)")
for p in images[:3]:
    print("  sample:", p)
mask_like = [p for p in images if "mask" in os.path.basename(p).lower()]
print("mask-like image files:", len(mask_like))

print("\nlabel keywords in image paths:")
low = [p.lower() for p in images]
for kw in KEYWORDS:
    n = sum(kw in p for p in low)
    if n:
        print(" ", kw, ":", n)

try:
    from PIL import Image
    sizes = collections.Counter()
    bad = 0
    for p in images:
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
        except Exception:
            bad += 1
    print("\nimage sizes (top 8):", dict(sizes.most_common(8)))
    print("unreadable images:", bad)
except ImportError:
    print("\nPIL nai, size check skipped")

hashes = collections.Counter()
for p in images:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    hashes[h.hexdigest()] += 1
dup_groups = sum(1 for v in hashes.values() if v > 1)
dup_files = sum(v - 1 for v in hashes.values() if v > 1)
print("\nexact-duplicate image groups:", dup_groups,
      "| extra duplicate files:", dup_files)

print("\nannotation files:", len(anns))
for p in anns[:10]:
    print(" ", p, round(os.path.getsize(p) / 1024, 1), "KB")
    try:
        if p.lower().endswith((".csv", ".tsv", ".txt")):
            with open(p, errors="ignore") as fh:
                for i, line in enumerate(fh):
                    if i >= 3:
                        break
                    print("    |", line.strip()[:160])
        elif p.lower().endswith(".json"):
            with open(p, errors="ignore") as fh:
                data = json.load(fh)
            print("    | json type:", type(data).__name__,
                  "len:", len(data) if hasattr(data, "__len__") else "-")
            if isinstance(data, dict):
                print("    | keys:", list(data.keys())[:10])
    except Exception as e:
        print("    | read error:", e)

print("\nDONE - ei full output-er screenshot pathao.")
