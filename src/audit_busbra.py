"""Audit BUS-BRA structure. Version: audit_busbra v1"""
import os, glob
from collections import Counter
root="data/busbra"
files=[p for p in glob.glob(root+"/**/*",recursive=True) if os.path.isfile(p)]
print("audit_busbra v1 total",len(files))
print(Counter(os.path.splitext(f)[1].lower() for f in files))
print(Counter(os.path.relpath(os.path.dirname(f),root) for f in files).most_common(10))
for f in files:
    if f.lower().endswith(".csv"):
        print(f); print(open(f,errors="ignore").readline().strip()); print(open(f,errors="ignore").readlines()[1].strip() if len(open(f,errors="ignore").readlines())>1 else "")
