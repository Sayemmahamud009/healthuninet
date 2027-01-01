# audit_pcos v1 - find PCOS zip/folders, count + duplicates
import os, hashlib, collections
print("audit_pcos v1")
for base in ["data/ovary_pcos", os.path.expanduser("~/Downloads")]:
    if not os.path.isdir(base):
        print(base, "missing"); continue
    print("==", base)
    for root, dirs, files in os.walk(base):
        if base.endswith("Downloads") and root != base:
            continue
        imgs = [f for f in files if f.lower().endswith((".jpg",".jpeg",".png"))]
        zips = [f for f in files if f.lower().endswith(".zip")]
        if imgs: print(os.path.relpath(root, base), len(imgs))
        for z in zips: print("zip:", z, os.path.getsize(os.path.join(root, z)))
