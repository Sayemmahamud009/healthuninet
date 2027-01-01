# audit_tn5000 v1
import os, collections
root="data/tn5000/TN5000_forReview"
print("audit_tn5000 v1"); print("root exists:",os.path.isdir(root))
ext=collections.Counter(); total=0; samples=[]
for dp,dn,fn in os.walk(root):
    for f in fn:
        total+=1; ext[os.path.splitext(f)[1].lower()]+=1
        if len(samples)<15: samples.append(os.path.join(dp,f))
print("total files:",total); print(ext.most_common(10))
for s in samples: print(s)
# look for annotation/label files
for dp,dn,fn in os.walk(root):
    print(dp, len(fn), fn[:3])
    if dp.count(os.sep)>4: dn[:]=[]
