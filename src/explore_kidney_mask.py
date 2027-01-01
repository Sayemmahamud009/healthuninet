"""Explore URI-CADS .mat masks. Version: explore_kidney_mask v1"""
import glob
from scipy.io import loadmat
files=sorted(glob.glob("data/kidney_uri/masks/*.mat"))
print("explore_kidney_mask v1, masks:",len(files))
for f in files[:3]:
    d=loadmat(f)
    print(f, {k:(v.shape,str(v.dtype)) for k,v in d.items() if not k.startswith("__")})
    for k,v in d.items():
        if not k.startswith("__"):
            import numpy as np
            print(" ",k,"min",np.min(v),"max",np.max(v),"unique sample",np.unique(v)[:10])
