# explore_uri_labels v1
import os, collections, re
root="data/kidney_uri/labels"
keys=collections.Counter(); diag=collections.Counter(); examples={}
for f in sorted(os.listdir(root))[:1985]:
    txt=open(os.path.join(root,f),errors="ignore").read()
    for line in txt.splitlines():
        if ":" in line:
            k,v=line.split(":",1); k=k.strip(); v=v.strip()
            keys[k]+=1
            if k.lower().startswith("global diagnosis"): diag[v]+=1
            examples.setdefault(k,[]).append((f,v))
print("keys:",dict(keys))
print("global diagnosis counts:",dict(diag))
for k,v in examples.items():
    print("\n",k,"examples:",v[:5])
# print one full file with diagnosis 0 and one with 1 if exist
shown=set()
for f in sorted(os.listdir(root), key=lambda x:int(re.sub(r"\D","",x) or 0)):
    txt=open(os.path.join(root,f),errors="ignore").read()
    m=re.search(r"Global diagnosis:\s*(\S+)",txt)
    if m and m.group(1) not in shown:
        shown.add(m.group(1)); print("\n--- full",f,"---\n",txt)
    if len(shown)>=3: break
