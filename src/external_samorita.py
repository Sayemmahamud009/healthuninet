# external_samorita v1 - organ model on Bangladeshi Samorita liver/kidney
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocess import preprocess
from train_transfer import TransferModel
print("external_samorita v1")
ORGANS=["breast","thyroid","liver","kidney"]
base="data/samorita/dataset publish"
seen=set(); items=[]
for coll in ["organ_classification_1","organ_classification_2"]:
    for folder,label in [("Liver","liver"),("Kidney","kidney")]:
        d=os.path.join(base,coll,folder)
        if not os.path.isdir(d): print("missing",d); continue
        for f in sorted(os.listdir(d)):
            p=os.path.join(d,f)
            if not os.path.isfile(p): continue
            h=hashlib.md5(open(p,"rb").read()).hexdigest()
            if h in seen: continue
            seen.add(h); items.append((p,label))
print("unique liver+kidney images:",len(items),
      "liver",sum(1 for _,l in items if l=="liver"),
      "kidney",sum(1 for _,l in items if l=="kidney"))
model=TransferModel(num_classes=4)
model.load_state_dict(torch.load("models/organ_mobilenet.pt",map_location="cpu"))
model.eval()
y_true=[]; y_pred=[]; probs=[]
with torch.no_grad():
    for i in range(0,len(items),32):
        batch=items[i:i+32]
        X=np.stack([preprocess(p) for p,_ in batch])
        x=torch.tensor(X).float().unsqueeze(1)/255.
        pr=torch.softmax(model(x),1).numpy()
        probs.append(pr); y_pred+=pr.argmax(1).tolist()
        y_true+=[ORGANS.index(l) for _,l in batch]
        print(f"{min(i+32,len(items))}/{len(items)}",flush=True)
probs=np.concatenate(probs)
print("EXTERNAL Samorita organ acc",round(accuracy_score(y_true,y_pred),3))
print(classification_report(y_true,y_pred,target_names=ORGANS,zero_division=0))
print("confusion rows=true breast/thyroid/liver/kidney")
print(confusion_matrix(y_true,y_pred,labels=[0,1,2,3]))
print("mean prob liver imgs:",probs[np.array(y_true)==2].mean(0).round(3))
print("mean prob kidney imgs:",probs[np.array(y_true)==3].mean(0).round(3))
