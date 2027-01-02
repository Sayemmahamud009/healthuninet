"""Build gallbladder cache for Kaggle. Version: make_gallbladder_cache v1"""
import os, sys, hashlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from train_gallbladder import discover, EXCLUDE_WORDS
from preprocess import preprocess

print("make_gallbladder_cache v1")
classes = discover("data/gallbladder")
kept = {n: p for n, p in classes.items()
        if not any(w in n.lower() for w in EXCLUDE_WORDS)}
names = sorted(kept)
seen, paths, labels = {}, [], []
for i, name in enumerate(names):
    for p in kept[name]:
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen[h] = i
        paths.append(p); labels.append(i)
keep_X, keep_y, skipped = [], [], 0
for p, lab in zip(paths, labels):
    try:
        keep_X.append(preprocess(p)); keep_y.append(lab)
    except Exception:
        skipped += 1
X = np.stack(keep_X); y = np.array(keep_y)
np.save("data/cache_gallbladder_X.npy", X)
np.save("data/cache_gallbladder_y.npy", y)
with open("data/gallbladder_classes.json", "w") as f:
    json.dump(names, f)
print("X", X.shape, "y", y.shape, "skipped", skipped)
print("counts", np.bincount(y))
print("classes", names)
print("done - zip data\\cache_gallbladder_*.npy + gallbladder_classes.json")
