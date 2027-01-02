"""Audit UIdataGB gallbladder dataset. Version: audit_gallbladder v1"""
import os, hashlib
from collections import Counter

print("audit_gallbladder v1")
ROOT = "data/gallbladder"
print("root exists:", os.path.isdir(ROOT))
counts = Counter(); exts = Counter(); hashes = {}
for dp, _, files in os.walk(ROOT):
    for f in files:
        p = os.path.join(dp, f)
        exts[os.path.splitext(f)[1].lower()] += 1
        rel = os.path.relpath(dp, ROOT)
        counts[rel] += 1
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            hashes.setdefault(h, []).append(p)
for k in sorted(counts):
    print(k, counts[k])
print("extensions:", dict(exts))
dup = {h: v for h, v in hashes.items() if len(v) > 1}
print("unique images:", len(hashes), "duplicated hashes:", len(dup))
for h, v in list(dup.items())[:5]:
    print("dup:", v)
