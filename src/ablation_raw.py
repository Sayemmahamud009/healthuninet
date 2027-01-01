"""Ablation raw resize for thyroid/kidney. Version: ablation_raw v1
Usage: python src/ablation_raw.py thyroid   (or kidney)
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from train_transfer import TransferModel
ORGAN=sys.argv[1]
CFG={"thyroid":({"benign":0,"malignant":1},"tn3k","acc 0.653 macroF1 0.648"),
     "kidney":({"healthy":0,"pathological":1},"kidney","acc 0.755 macroF1 0.661")}
LABELS,PREFIX,COMPARE=CFG[ORGAN]
def cache(split):
    p=f"data/cache_{PREFIX}_raw_{split}.npy"
    if os.path.exists(p): return np.load(p)
    df=pd.read_csv(f"data/{PREFIX}_{split}.csv"); imgs=[]
    for _,r in df.iterrows():
        im=cv2.imread(r["image_path"],cv2.IMREAD_GRAYSCALE)
        imgs.append(cv2.resize(im,(256,256)))
    a=np.stack(imgs); np.save(p,a); return a
class DS(Dataset):
    def __init__(s,split,aug=False):
        s.x=cache(split); s.y=pd.read_csv(f"data/{PREFIX}_{split}.csv")["label"].map(LABELS).values; s.aug=aug
    def __len__(s): return len(s.y)
    def __getitem__(s,i):
        im=s.x[i].astype(np.float32)/255.
        if s.aug:
            if np.random.rand()<.5: im=np.fliplr(im).copy()
            if np.random.rand()<.5: im=np.flipud(im).copy()
        return torch.tensor(im).unsqueeze(0), int(s.y[i])
def ev(m,dl):
    m.eval(); yt,yp=[],[]
    with torch.no_grad():
        for x,y in dl: yp+=m(x).argmax(1).tolist(); yt+=y.tolist()
    return accuracy_score(yt,yp), f1_score(yt,yp,average="macro",zero_division=0), yt, yp
print(f"ablation_raw v1 {ORGAN} (raw resize, NO preprocessing)")
tr,va,te=DS("train",True),DS("val"),DS("test")
print("train",len(tr),"val",len(va),"test",len(te))
trl=DataLoader(tr,32,shuffle=True); val=DataLoader(va,32); tel=DataLoader(te,32)
counts=np.bincount(tr.y,minlength=2); w=torch.tensor(len(tr)/(2*counts),dtype=torch.float32)
crit=nn.CrossEntropyLoss(weight=w); model=TransferModel(2); best=-1; best_state=None
for p in model.features.parameters(): p.requires_grad=False
opt=torch.optim.AdamW(model.classifier.parameters(),lr=1e-3,weight_decay=1e-4)
for ep in range(3):
    model.train()
    for x,y in trl:
        opt.zero_grad(); loss=crit(model(x),y); loss.backward(); opt.step()
    a,f,_,_=ev(model,val); print(f"[head] epoch {ep+1}/3 val_acc {a:.3f} val_macroF1 {f:.3f}")
for p in model.parameters(): p.requires_grad=True
opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
for ep in range(10):
    model.train()
    for x,y in trl:
        opt.zero_grad(); loss=crit(model(x),y); loss.backward(); opt.step()
    a,f,_,_=ev(model,val); print(f"[finetune] epoch {ep+1}/10 val_acc {a:.3f} val_macroF1 {f:.3f}")
    if f>best: best=f; best_state={k:v.clone() for k,v in model.state_dict().items()}; print("  saved best")
model.load_state_dict(best_state); a,f,yt,yp=ev(model,tel)
print(f"TEST {ORGAN} (raw) acc {a:.3f} macroF1 {f:.3f}")
print(classification_report(yt,yp,target_names=list(LABELS),zero_division=0))
torch.save(best_state,f"models/{ORGAN}_raw.pt"); print(f"saved models/{ORGAN}_raw.pt")
print("COMPARE full pipeline:",COMPARE)
