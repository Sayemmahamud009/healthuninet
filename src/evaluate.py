"""Full evaluation table. Version: evaluate v1
Run: python src/evaluate.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score
from train_transfer import TransferModel
def load_cache(p): return np.load(p)
def predict(model,x):
    model.eval(); probs=[]
    with torch.no_grad():
        for i in range(0,len(x),32):
            b=torch.tensor(x[i:i+32].astype(np.float32)/255.).unsqueeze(1)
            probs.append(torch.softmax(model(b),1).numpy())
    return np.concatenate(probs)
def run(name,model_path,nc,cache,label_csv,labels):
    x=load_cache(cache); y=pd.read_csv(label_csv)["label"].map(labels).values
    m=TransferModel(nc); m.load_state_dict(torch.load(model_path,map_location="cpu"))
    t0=time.time(); p=predict(m,x); dt=(time.time()-t0)/len(x)*1000
    pred=p.argmax(1); acc=accuracy_score(y,pred); f1=f1_score(y,pred,average="macro",zero_division=0)
    try:
        auc=roc_auc_score(y,p,multi_class="ovr",average="macro") if nc>2 else roc_auc_score(y,p[:,1])
    except Exception: auc=float("nan")
    rec=recall_score(y,pred,average=None,zero_division=0)
    params=sum(q.numel() for q in m.parameters())
    print(f"{name}: n={len(y)} acc={acc:.3f} macroF1={f1:.3f} AUROC={auc:.3f} latency={dt:.1f}ms/img params={params}")
    print("  recall:", {k:round(float(rec[v]),3) for k,v in labels.items()})
    return acc,f1,auc,dt,params
print("evaluate v1")
run("organ 4-class","models/organ_mobilenet.pt",4,"data/cache_organ_test.npy","data/organ_test.csv",{"breast":0,"thyroid":1,"liver":2,"kidney":3}) if os.path.exists("data/cache_organ_test.npy") else print("organ cache missing - skip")
run("breast raw","models/busi_raw.pt",3,"data/cache_busi_raw_test.npy","data/busi_test.csv",{"benign":0,"malignant":1,"normal":2})
run("thyroid raw","models/thyroid_raw.pt",2,"data/cache_tn3k_raw_test.npy","data/tn3k_test.csv",{"benign":0,"malignant":1})
run("liver raw","models/liver_mobilenet.pt",2,"data/cache_liver_raw_test.npy","data/liver_test.csv",{"normal":0,"fatty":1})
run("kidney full","models/kidney_mobilenet.pt",2,"data/cache_kidney_test.npy","data/kidney_test.csv",{"healthy":0,"pathological":1})
