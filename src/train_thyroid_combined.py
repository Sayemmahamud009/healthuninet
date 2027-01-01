# train_thyroid_combined v1 (TN3K + TN5000, raw resize)
import os, sys, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, f1_score
from train_transfer import TransferModel
print("train_thyroid_combined v1")
rng=np.random.default_rng(42)
def tn3k(split):
    df=pd.read_csv(f"data/tn3k_{split}.csv"); X=np.load(f"data/cache_tn3k_raw_{split}.npy")
    return X, df["label"].map({"benign":0,"malignant":1}).values
root="data/tn5000/TN5000_forReview"
def tn5000(split):
    ids=[l.strip() for l in open(f"{root}/ImageSets/Main/{split}.txt") if l.strip()]
    cache=f"data/cache_tn5000_raw_{split}.npy"; ycache=f"data/cache_tn5000_raw_{split}_y.npy"
    if os.path.exists(cache): return np.load(cache), np.load(ycache)
    X=[]; y=[]
    for i in ids:
        im=cv2.imread(f"{root}/JPEGImages/{i}.jpg",cv2.IMREAD_GRAYSCALE)
        X.append(cv2.resize(im,(256,256)))
        r=ET.parse(f"{root}/Annotations/{i}.xml").getroot()
        y.append(int(r.find("object").findtext("name")))  # 0 benign 1 malignant
    X=np.stack(X); y=np.array(y); np.save(cache,X); np.save(ycache,y); return X,y
parts={}
for name in ["train","val","test"]:
    X1,y1=tn3k(name); X2,y2=tn5000(name)
    parts[name]=(np.concatenate([X1,X2]),np.concatenate([y1,y2]))
    print(name,len(parts[name][1]),"tn3k",len(y1),"tn5000",len(y2),
          "benign",int((parts[name][1]==0).sum()),"malignant",int((parts[name][1]==1).sum()))
class DS(Dataset):
    def __init__(s,X,y,aug=False): s.X,s.y,s.aug=X,y,aug
    def __len__(s): return len(s.y)
    def __getitem__(s,i):
        im=s.X[i]
        if s.aug:
            if rng.random()<0.5: im=np.fliplr(im)
            if rng.random()<0.5: im=np.flipud(im)
        return torch.tensor(np.ascontiguousarray(im)).float().unsqueeze(0)/255., int(s.y[i])
dev="cuda" if torch.cuda.is_available() else "cpu"; print("device",dev)
model=TransferModel(2).to(dev)
counts=np.bincount(parts["train"][1],minlength=2).astype(float)
w=torch.tensor(len(parts["train"][1])/(2*counts),dtype=torch.float32).to(dev)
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
model.load_state_dict(state); torch.save(state,"models/thyroid_combined.pt")
_,acc,f1=run(loaders["test"]); print(f"TEST combined acc {acc:.3f} macroF1 {f1:.3f}")
X,y=parts["test"]; n1=len(tn3k("test")[1])
for name,sl in [("TN3K part",slice(0,n1)),("TN5000 part",slice(n1,None))]:
    ld=DataLoader(DS(X[sl],y[sl]),batch_size=32); P=[];Y=[]
    model.eval()
    with torch.no_grad():
        for x,yy in ld: P+=model(x.to(dev)).argmax(1).cpu().tolist(); Y+=yy.tolist()
    print(name,f"acc {accuracy_score(Y,P):.3f} macroF1 {f1_score(Y,P,average='macro'):.3f}")
    print(classification_report(Y,P,target_names=["benign","malignant"],zero_division=0))
print("compare old thyroid raw: acc 0.686 macroF1 0.679 (TN3K test)")
