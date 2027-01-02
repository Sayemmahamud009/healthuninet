"""External check: Samorita normal gallbladder vs disease model.
Version: external_gallbladder_normal v2 (strict=False)"""
import os, sys, glob, hashlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from preprocess import preprocess
from train_transfer import TransferModel

print("external_gallbladder_normal v2 (strict=False)")
names = json.load(open("data/gallbladder_classes.json"))
model = TransferModel(num_classes=len(names))
model.load_state_dict(torch.load("models/gallbladder_disease.pt", map_location="cpu"), strict=False)
model.eval()
root = "data/samorita/dataset publish/organ_classification+anomaly_detection/normal"
paths = []
for dp, _, files in os.walk(root):
    if os.path.basename(dp).lower() in ("gb", "gallbladder"):
        paths += [os.path.join(dp, f) for f in files
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
seen, uniq = set(), []
for p in paths:
    h = hashlib.md5(open(p, "rb").read()).hexdigest()
    if h not in seen:
        seen.add(h); uniq.append(p)
print("Samorita normal GB unique:", len(uniq))
probs = []
with torch.no_grad():
    for i in range(0, len(uniq), 32):
        batch = []
        for p in uniq[i:i+32]:
            try:
                batch.append(preprocess(p))
            except Exception:
                pass
        if not batch:
            continue
        x = torch.from_numpy(np.stack(batch)).float() / 255.0
        probs.append(torch.softmax(model(x.unsqueeze(1)), 1).numpy())
P = np.concatenate(probs)
print("mean prob per disease class:")
for n, m in zip(names, P.mean(0)):
    print(f"  {n}: {m:.3f}")
print("max confidence: mean", round(float(P.max(1).mean()), 3),
      "median", round(float(np.median(P.max(1))), 3))
print("fraction with max prob >= 0.65:", round(float((P.max(1) >= 0.65).mean()), 3))
print("fraction with max prob >= 0.90:", round(float((P.max(1) >= 0.90).mean()), 3))
from collections import Counter
print("top-1 class counts:", Counter([names[i] for i in P.argmax(1)]))
