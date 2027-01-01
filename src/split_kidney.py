# split_kidney v1 - URI-CADS healthy/pathological stratified split
import os, re
import pandas as pd
from sklearn.model_selection import train_test_split
rows=[]
for f in os.listdir("data/kidney_uri/labels"):
    if not f.endswith(".txt"): continue
    txt=open(os.path.join("data/kidney_uri/labels",f),errors="ignore").read()
    m=re.search(r"Image filename:\s*(\S+)",txt); d=re.search(r"Global diagnosis:\s*(\d+)",txt)
    if not m or not d: continue
    img=os.path.join("data/kidney_uri/images",m.group(1))
    if os.path.exists(img):
        rows.append({"image_path":img,"label":"pathological" if d.group(1)=="1" else "healthy","organ":"kidney"})
df=pd.DataFrame(rows); print(df["label"].value_counts().to_dict(), "total", len(df))
train,rest=train_test_split(df,test_size=0.30,stratify=df["label"],random_state=42)
val,test=train_test_split(rest,test_size=0.50,stratify=rest["label"],random_state=42)
for name,part in [("train",train),("val",val),("test",test)]:
    part.to_csv(f"data/kidney_{name}.csv",index=False)
    print(name,len(part),part["label"].value_counts().to_dict())
print("overlap train/test:",len(set(train.image_path)&set(test.image_path)))
