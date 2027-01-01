"""External validation: BUSI-trained breast model on BUS-BRA. Version: external_busbra v1"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from train_transfer import TransferModel
print("external_busbra v1")
df=pd.read_csv("data/busbra/BUSBRA/bus_data.csv")
print(df["Pathology"].value_counts().to_dict(), "total", len(df))
model=TransferModel(3); model.load_state_dict(torch.load("models/busi_raw.pt",map_location="cpu")); model.eval()
probs=[]; missing=0
for _,r in df.iterrows():
    p=f"data/busbra/BUSBRA/Images/{r['ID']}.png"
    im=cv2.imread(p,cv2.IMREAD_GRAYSCALE)
    if im is None: missing+=1; probs.append([np.nan]*3); continue
    x=torch.tensor(cv2.resize(im,(256,256)).astype(np.float32)/255.).unsqueeze(0).unsqueeze(0)
    with torch.no_grad(): probs.append(torch.softmax(model(x),1)[0].numpy())
probs=np.array(probs); ok=~np.isnan(probs[:,0]); df=df[ok]; probs=probs[ok]
print("missing",missing,"tested",len(df))
y=(df["Pathology"]=="malignant").astype(int).values
# benign score = benign+normal prob, malignant score = malignant prob
score=probs[:,1]; pred=(score>0.5).astype(int)
print(f"EXTERNAL BUS-BRA acc {accuracy_score(y,pred):.3f} macroF1 {f1_score(y,pred,average='macro'):.3f} AUROC {roc_auc_score(y,score):.3f}")
print(classification_report(y,pred,target_names=["benign","malignant"],zero_division=0))
print("COMPARE internal BUSI test acc 0.786 (3-class)")
