# make_organ8_cache v1 - 8-organ caches for Kaggle
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from train_organ_v7 import organ_split
print("make_organ8_cache v1")
for split in ["train","val","test"]:
    X,y=organ_split(split)
    np.save(f"data/cache_organ8_{split}.npy",X)
    np.save(f"data/cache_organ8_{split}_y.npy",y)
    print(split,X.shape,np.bincount(y,minlength=8))
print("done - now zip cache_organ8_*.npy")
