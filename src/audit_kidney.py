# audit_kidney v1 - explore downloaded kidney datasets (Open Kidney + URI-CADS)
import os, collections
for root in ["data/kidney", "data/kidney_uri", os.path.expanduser("~/Downloads")]:
    print("\n===", root, "exists:", os.path.isdir(root))
    if not os.path.isdir(root):
        continue
    ext = collections.Counter()
    total = 0
    for dp, dn, fn in os.walk(root):
        depth = dp[len(root):].count(os.sep)
        if depth <= 2:
            print(" ", dp, len(fn), "files")
        for f in fn:
            total += 1
            ext[os.path.splitext(f)[1].lower()] += 1
    print(" total files:", total)
    print(" extensions:", dict(ext.most_common(15)))
