"""Confusion matrices + organ AUROC. Version: confusion v1"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score
from train_transfer import TransferModel
print("confusion v1")
os.makedirs("results",exist_ok=True)
def predict(model_path,nclass,X):
    m=TransferModel(nclass); m.load_state_dict(torch.load(model_path,map_location="cpu")); m.eval()
    out=[]
    with torch.no_grad():
        for i in range(0,len(X),32):
            x=torch.tensor(X[i:i+32]).float().unsqueeze(1)/255.
            out.append(torch.softmax(m(x),1).numpy())
    return np.concatenate(out)
def save_cm(y,pred,labels,name):
    cm=confusion_matrix(y,pred,labels=range(len(labels)))
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(labels)),labels); ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name)
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j,i,cm[i,j],ha="center",color="black")
    fig.tight_layout(); fig.savefig(f"results/cm_{name}.png",dpi=150); plt.close(fig)
    print(name,"acc",round(accuracy_score(y,pred),3)); print(cm)
# organ test: breast(BUSI+BUS-BRA caches) thyroid liver kidney
parts=[(np.concatenate([np.load("data/cache_busi_test.npy"),np.load("data/cache_busbra_test.npy")]),0),
       (np.load("data/cache_tn3k_test.npy"),1),(np.load("data/cache_liver_test.npy"),2),
       (np.load("data/cache_kidney_test.npy"),3)]
X=np.concatenate([p[0] for p in parts]); y=np.concatenate([np.full(len(p[0]),p[1]) for p in parts])
probs=predict("models/organ_mobilenet.pt",4,X)
print("organ AUROC macro OVR",round(roc_auc_score(y,probs,multi_class="ovr",average="macro"),3))
save_cm(y,probs.argmax(1),["breast","thyroid","liver","kidney"],"organ")
# diseases
jobs=[("breast","models/busi_combined.pt",3,"data/cache_breast_combined_test.npy","data/cache_breast_combined_test_y.npy",["benign","malignant","normal"]),
      ("thyroid","models/thyroid_raw.pt",2,"data/cache_tn3k_raw_test.npy",None,["benign","malignant"]),
      ("liver","models/liver_mobilenet.pt",2,"data/cache_liver_raw_test.npy",None,["normal","fatty"]),
      ("kidney","models/kidney_mobilenet.pt",2,"data/cache_kidney_test.npy",None,["healthy","pathological"])]
csvs={"thyroid":("data/tn3k_test.csv","label",{"benign":0,"malignant":1}),
      "liver":("data/liver_test.csv","label",{"normal":0,"fatty":1}),
      "kidney":("data/kidney_test.csv","label",{"healthy":0,"pathological":1})}
for name,mp,nc,cache,ycache,labels in jobs:
    X=np.load(cache)
    if ycache: y=np.load(ycache)
    else:
        path,col,mp2=csvs[name]; y=pd.read_csv(path)[col].map(mp2).values
    probs=predict(mp,nc,X); save_cm(y,probs.argmax(1),labels,name)
print("saved results/cm_*.png")
