"""Kidney segmentation U-Net on URI-CADS masks. Version: train_seg_kidney v1
Run: python src/train_seg_kidney.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset
from train_seg import SmallUNet
def build(split):
    ip=f"data/cache_segkid_{split}_img.npy"; mp=f"data/cache_segkid_{split}_msk.npy"
    if os.path.exists(ip) and os.path.exists(mp): return np.load(ip),np.load(mp)
    df=pd.read_csv(f"data/kidney_{split}.csv"); imgs=[]; msks=[]
    for _,r in df.iterrows():
        im=cv2.imread(r["image_path"],cv2.IMREAD_GRAYSCALE)
        name=os.path.splitext(os.path.basename(r["image_path"]))[0]
        m=loadmat(f"data/kidney_uri/masks/{name}.mat")["mask"]
        imgs.append(cv2.resize(im,(256,256)))
        msks.append(cv2.resize(m,(256,256),interpolation=cv2.INTER_NEAREST)*255)
    a,b=np.stack(imgs),np.stack(msks); np.save(ip,a); np.save(mp,b); return a,b
class DS(Dataset):
    def __init__(s,split,aug=False):
        s.x,s.m=build(split); s.aug=aug
    def __len__(s): return len(s.x)
    def __getitem__(s,i):
        im=s.x[i].astype(np.float32)/255.; m=(s.m[i]>127).astype(np.float32)
        if s.aug:
            if np.random.rand()<.5: im=np.fliplr(im).copy(); m=np.fliplr(m).copy()
            if np.random.rand()<.5: im=np.flipud(im).copy(); m=np.flipud(m).copy()
        return torch.tensor(im).unsqueeze(0), torch.tensor(m).unsqueeze(0)
def dice_iou(model,dl):
    model.eval(); inter=union=pred_sum=true_sum=0
    with torch.no_grad():
        for x,m in dl:
            p=(torch.sigmoid(model(x))>0.5).float()
            inter+=(p*m).sum().item(); union+=((p+m)>0).sum().item()
            pred_sum+=p.sum().item(); true_sum+=m.sum().item()
    return 2*inter/(pred_sum+true_sum+1e-9), inter/(union+1e-9)
print("train_seg_kidney v1")
tr,va,te=DS("train",True),DS("val"),DS("test")
print("train",len(tr),"val",len(va),"test",len(te),"mask frac",float((tr.m>127).mean()))
trl=DataLoader(tr,16,shuffle=True); val=DataLoader(va,16); tel=DataLoader(te,16)
model=SmallUNet(32); print("params",sum(p.numel() for p in model.parameters()))
opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
bce=nn.BCEWithLogitsLoss(); best=-1
for ep in range(1,41):
    model.train(); tot=0
    for x,m in trl:
        opt.zero_grad(); logits=model(x); prob=torch.sigmoid(logits)
        dice_loss=1-(2*(prob*m).sum()+1)/(prob.sum()+m.sum()+1)
        loss=0.5*bce(logits,m)+dice_loss
        loss.backward(); opt.step(); tot+=loss.item()*len(x)
    d,iou=dice_iou(model,val)
    print(f"epoch {ep}/40 loss {tot/len(tr):.4f} val Dice {d:.3f} IoU {iou:.3f}")
    if d>best:
        best=d; torch.save(model.state_dict(),"models/seg_kidney.pt"); print("  saved best")
model.load_state_dict(torch.load("models/seg_kidney.pt"))
d,iou=dice_iou(model,tel); print(f"TEST kidney Dice {d:.3f} IoU {iou:.3f}")
