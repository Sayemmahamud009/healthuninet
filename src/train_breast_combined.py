"""BUSI + BUS-BRA combined breast training. Version: train_breast_combined v1"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from train_transfer import TransferModel
print("train_breast_combined v1")
rng=np.random.default_rng(42)
# BUSI raw caches + labels from split csvs
def busi(split):
    df=pd.read_csv(f"data/busi_{split}.csv"); X=np.load(f"data/cache_busi_raw_{split}.npy")
    y=df["label"].map({"benign":0,"malignant":1,"normal":2}).values; return X,y
# BUS-BRA
df=pd.read_csv("data/busbra/BUSBRA/bus_data.csv")
tr,te=train_test_split(df,test_size=0.15,random_state=42,stratify=df["Pathology"])
tr,va=train_test_split(tr,test_size=0.176,random_state=42,stratify=tr["Pathology"])
def load(d):
    X=np.stack([cv2.resize(cv2.imread(f"data/busbra/BUSBRA/Images/{i}.png",cv2.IMREAD_GRAYSCALE),(256,256)) for i in d["ID"]])
    y=d["Pathology"].map({"benign":0,"malignant":1}).values; return X,y
parts={}
for name,d in [("train",tr),("val",va),("test",te)]:
    Xb,yb=busi(name); X2,y2=load(d)
    parts[name]=(np.concatenate([Xb,X2]),np.concatenate([yb,y2]))
    print(name,len(parts[name][1]),"busi",len(yb),"busbra",len(y2))
np.save("data/cache_breast_combined_test.npy",parts["test"][0]); np.save("data/cache_breast_combined_test_y.npy",parts["test"][1])
class DS(Dataset):
    def __init__(s,X,y,aug=False): s.X,s.y,s.aug=X,y,aug
    def __len__(s): return len(s.y)
    def __getitem__(s,i):
        im=s.X[i]
        if s.aug:
            if rng.random()<0.5: im=np.fliplr(im)
            if rng.random()<0.5: im=np.flipud(im)
        return torch.tensor(np.ascontiguousarray(im)).float().unsqueeze(0)/255., int(s.y[i])
dev="cuda" if torch.cuda.is_available() else "cpu"
model=TransferModel(3).to(dev)
counts=np.bincount(parts["train"][1],minlength=3).astype(float)
w=torch.tensor(len(parts["train"][1])/(3*counts),dtype=torch.float32).to(dev)
lossf=nn.CrossEntropyLoss(weight=w)
def run(loader,opt=None):
    model.train(opt is not None); tot=0; P=[]; Y=[]
    for x,y in loader:
        x,y=x.to(dev),y.to(dev)
        with torch.set_grad_enabled(opt is not None):
            out=model(x); loss=lossf(out,y)
            if opt: opt.zero_grad(); loss.backward(); opt.step()
        tot+=loss.item()*len(x); P+=out.argmax(1).cpu().tolist(); Y+=y.cpu().tolist()
    return tot/len(loader.dataset), accuracy_score(Y,P), f1_score(Y,P,average="macro")
loaders={k:DataLoader(DS(*parts[k],aug=k=="train"),batch_size=32,shuffle=k=="train") for k in parts}
best=-1; state=None
for phase,epochs,lr,freeze in [("head",3,1e-3,True),("finetune",12,1e-4,False)]:
    for p in model.features.parameters(): p.requires_grad=not freeze
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    for ep in range(1,epochs+1):
        tl,_,_=run(loaders["train"],opt); _,va_acc,va_f1=run(loaders["val"])
        print(f"{phase} epoch {ep} loss {tl:.4f} val acc {va_acc:.3f} macroF1 {va_f1:.3f}",flush=True)
        if va_f1>best: best=va_f1; state={k:v.cpu().clone() for k,v in model.state_dict().items()}; print(" saved best")
model.load_state_dict(state); torch.save(state,"models/busi_combined.pt")
_,acc,f1=run(loaders["test"]); print(f"TEST combined acc {acc:.3f} macroF1 {f1:.3f}")
# BUSI-only and BUS-BRA-only test breakdown
X,y=parts["test"]; n_busi=len(busi("test")[1])
for name,sl in [("BUSI part",slice(0,n_busi)),("BUS-BRA part",slice(n_busi,None))]:
    ld=DataLoader(DS(X[sl],y[sl]),batch_size=32); P=[];Y=[]
    model.eval()
    with torch.no_grad():
        for x,yy in ld: P+=model(x.to(dev)).argmax(1).cpu().tolist(); Y+=yy.tolist()
    print(name, f"acc {accuracy_score(Y,P):.3f} macroF1 {f1_score(Y,P,average='macro'):.3f}")
    print(classification_report(Y,P,target_names=["benign","malignant","normal"],zero_division=0))
