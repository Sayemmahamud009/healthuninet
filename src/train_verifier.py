"""Learned Bi-GRU report verifier. Version: train_verifier v2 (5 organs + abnormal)
Generates report texts from report.py templates with wording variations,
trains a Bi-GRU to predict (organ, finding) from report text alone.
At inference, verifier prediction must match image findings (closed loop).
Also tests corrupted reports (wrong organ/finding word) -> must be caught.
"""
import os, sys, random, re
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from report import generate_report, FINDING_TEXT
print("train_verifier v2 (5 organs + abnormal)")
random.seed(42); np.random.seed(42); torch.manual_seed(42)
ORGANS=["breast","thyroid","liver","kidney","ovary"]
FINDINGS=["benign","malignant","normal","fatty","healthy","pathological","abnormal"]
PAIRS=[(o,f) for (o,f) in FINDING_TEXT if o in ORGANS and not (o=="kidney" and f=="normal")]
SYN={"seen":"noted","features":"characteristics","advised":"recommended","approximately":"about",
     "scanned":"examined","increased":"raised","appears":"looks","suspicious":"concerning"}
def vary(text):
    for a,b in SYN.items():
        if random.random()<0.4: text=re.sub(rf"\b{a}\b",b,text,flags=re.I)
    if random.random()<0.3: text=text.replace("ULTRASOUND REPORT (AI-assisted, research prototype)","Ultrasound report")
    return text
samples=[]
for organ,finding in PAIRS:
    for i in range(300):
        conf=random.uniform(0.5,0.99); area=random.uniform(1,20) if random.random()<0.7 else None
        r=generate_report(organ,finding,random.uniform(0.8,1.0),conf,area)
        samples.append((vary(r["text"]),ORGANS.index(organ),FINDINGS.index(finding)))
random.shuffle(samples)
vocab={"<pad>":0,"<unk>":1}
for t,_,_ in samples:
    for w in re.findall(r"[a-z]+",t.lower()):
        if w not in vocab: vocab[w]=len(vocab)
print("samples",len(samples),"vocab",len(vocab))
def enc(t):
    ids=[vocab.get(w,1) for w in re.findall(r"[a-z]+",t.lower())][:80]
    return ids+[0]*(80-len(ids))
class DS(Dataset):
    def __init__(s,data): s.data=data
    def __len__(s): return len(s.data)
    def __getitem__(s,i):
        t,o,f=s.data[i]; return torch.tensor(enc(t)),o,f
n=len(samples); tr,va,te=samples[:int(.7*n)],samples[int(.7*n):int(.85*n)],samples[int(.85*n):]
class Verifier(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb=nn.Embedding(len(vocab),64,padding_idx=0)
        s.gru=nn.GRU(64,128,batch_first=True,bidirectional=True)
        s.organ_head=nn.Linear(256,len(ORGANS)); s.find_head=nn.Linear(256,len(FINDINGS))
    def forward(s,x):
        _,h=s.gru(s.emb(x)); h=torch.cat([h[0],h[1]],1)
        return s.organ_head(h),s.find_head(h)
model=Verifier(); print("params",sum(p.numel() for p in model.parameters()))
opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4); lossf=nn.CrossEntropyLoss()
def run(data,train=False):
    dl=DataLoader(DS(data),batch_size=32,shuffle=train); model.train(train)
    oc=fc=tot=0; loss_sum=0
    for x,o,f in dl:
        with torch.set_grad_enabled(train):
            po,pf=model(x); loss=lossf(po,o)+lossf(pf,f)
            if train: opt.zero_grad(); loss.backward(); opt.step()
        loss_sum+=loss.item()*len(x); oc+=(po.argmax(1)==o).sum().item(); fc+=(pf.argmax(1)==f).sum().item(); tot+=len(x)
    return loss_sum/tot,oc/tot,fc/tot
best=-1
for ep in range(1,16):
    tl,_,_=run(tr,True); _,vo,vf=run(va)
    print(f"epoch {ep} loss {tl:.4f} val organ {vo:.3f} finding {vf:.3f}")
    if vo+vf>best: best=vo+vf; torch.save({"state":model.state_dict(),"vocab":vocab},"models/verifier_bigru.pt")
ckpt=torch.load("models/verifier_bigru.pt"); model.load_state_dict(ckpt["state"])
_,to,tf=run(te); print(f"TEST verifier organ acc {to:.3f} finding acc {tf:.3f}")
# corrupted report test: swap organ word -> verifier should disagree with original
model.eval(); caught=total=0
for organ,finding in PAIRS:
    r=generate_report(organ,finding,1.0,0.9,5.0)
    for wrong in ORGANS:
        if wrong==organ: continue
        bad=re.sub(organ,wrong,r["text"],flags=re.I)
        with torch.no_grad(): po,pf=model(torch.tensor([enc(bad)]))
        total+=1; caught+= int(ORGANS[po.argmax(1).item()]!=organ)
print(f"corrupted-report detection: {caught}/{total} = {caught/total:.3f}")
