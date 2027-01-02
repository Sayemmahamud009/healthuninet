"""Build baseline caches: breast + thyroid combined splits, same as
MobileNet training. Version: make_baseline_cache v1"""
import os, sys, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

print("make_baseline_cache v1")
# --- breast: BUSI + BUS-BRA, same split as train_breast_combined ---
def busi(split):
    df = pd.read_csv(f"data/busi_{split}.csv")
    X = np.load(f"data/cache_busi_raw_{split}.npy")
    return X, df["label"].map({"benign": 0, "malignant": 1, "normal": 2}).values

df = pd.read_csv("data/busbra/BUSBRA/bus_data.csv")
tr, te = train_test_split(df, test_size=0.15, random_state=42, stratify=df["Pathology"])
tr, va = train_test_split(tr, test_size=0.176, random_state=42, stratify=tr["Pathology"])

def load_bra(d):
    X = np.stack([cv2.resize(cv2.imread(
        f"data/busbra/BUSBRA/Images/{i}.png", cv2.IMREAD_GRAYSCALE), (256, 256))
        for i in d["ID"]])
    return X, d["Pathology"].map({"benign": 0, "malignant": 1}).values

for name, d in [("train", tr), ("val", va), ("test", te)]:
    Xb, yb = busi(name); X2, y2 = load_bra(d)
    X = np.concatenate([Xb, X2]); y = np.concatenate([yb, y2])
    np.save(f"data/cache_base_breast_{name}.npy", X)
    np.save(f"data/cache_base_breast_{name}_y.npy", y)
    print("breast", name, X.shape, np.bincount(y, minlength=3), "busi_n", len(yb))

# --- thyroid: TN3K + TN5000, same split as train_thyroid_combined ---
def tn3k(split):
    df = pd.read_csv(f"data/tn3k_{split}.csv")
    X = np.load(f"data/cache_tn3k_raw_{split}.npy")
    return X, df["label"].map({"benign": 0, "malignant": 1}).values

root = "data/tn5000/TN5000_forReview"
def tn5000(split):
    return (np.load(f"data/cache_tn5000_raw_{split}.npy"),
            np.load(f"data/cache_tn5000_raw_{split}_y.npy"))

for name in ["train", "val", "test"]:
    X1, y1 = tn3k(name); X2, y2 = tn5000(name)
    X = np.concatenate([X1, X2]); y = np.concatenate([y1, y2])
    np.save(f"data/cache_base_thyroid_{name}.npy", X)
    np.save(f"data/cache_base_thyroid_{name}_y.npy", y)
    print("thyroid", name, X.shape, np.bincount(y, minlength=2), "tn3k_n", len(y1))
print("done - zip data\\cache_base_*.npy")
