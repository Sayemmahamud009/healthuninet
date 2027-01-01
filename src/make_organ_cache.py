# make_organ_cache v1 - build organ caches locally, zip for Kaggle
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from train_organ import organ_split
print("make_organ_cache v1")
for split in ["train","val","test"]:
    X,y=organ_split(split)
    np.save(f"data/cache_organ6_{split}.npy",X)
    np.save(f"data/cache_organ6_{split}_y.npy",y)
    print(split,X.shape,np.bincount(y,minlength=4))
print("done - now zip cache_organ6_*.npy")
