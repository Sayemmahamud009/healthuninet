# train_anomaly v1 - ovary + liver normal/abnormal from Samorita (phone-photo augmentation included)
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from preprocess import preprocess
from train_transfer import TransferModel

print("train_anomaly v4 (skip unreadable)")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "data/samorita/dataset publish/organ_classification+anomaly_detection"
JOBS = {"ovary": "ovaries"}

class DS(Dataset):
    def __init__(self, X, y, aug=False): self.X, self.y, self.aug = X, y, aug
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).float() / 255.0
        x = x.unsqueeze(0)
        if self.aug:
            if torch.rand(()) < 0.5: x = torch.flip(x, [2])
            if torch.rand(()) < 0.5: x = torch.flip(x, [1])
            # phone-photo simulation: brightness/contrast/gamma/blur/noise/rotate
            x = torch.clamp(x * (0.85 + 0.3 * torch.rand(())) + (torch.rand(()) - 0.5) * 0.1, 0, 1)
            if torch.rand(()) < 0.3: x = torch.clamp(x ** (0.85 + 0.3 * torch.rand(())), 0, 1)
            if torch.rand(()) < 0.2: x = torch.clamp(x + torch.randn_like(x) * 0.02, 0, 1)
            if torch.rand(()) < 0.2:
                k = torch.ones(1, 1, 3, 3) / 9.0
                x = torch.nn.functional.conv2d(x.unsqueeze(0), k, padding=1)[0]
            if torch.rand(()) < 0.5:
                ang = (torch.rand(()) - 0.5) * 0.2
                cos, sin = torch.cos(ang), torch.sin(ang)
                theta = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]]).unsqueeze(0)
                grid = torch.nn.functional.affine_grid(theta, x.unsqueeze(0).shape, align_corners=False)
                x = torch.nn.functional.grid_sample(x.unsqueeze(0), grid, align_corners=False)[0]
        return x, int(self.y[i])

def run_epochs(model, tr, va, crit, opt, epochs, phase, best, save):
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        model.eval(); yt, yp = [], []
        with torch.no_grad():
            for xb, yb in va:
                yp += model(xb.to(DEVICE)).argmax(1).cpu().tolist(); yt += yb.tolist()
        f1 = f1_score(yt, yp, average="macro", zero_division=0)
        print(f"{phase} epoch {ep} loss {tot/len(tr.dataset):.4f} val acc {accuracy_score(yt,yp):.3f} macroF1 {f1:.3f}")
        if f1 > best:
            best = f1; torch.save(model.state_dict(), save); print("  saved best")
    return best

for organ, folder in JOBS.items():
    seen, paths, labels = set(), [], []
    def add(d, lab):
        if not os.path.isdir(d): return
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not os.path.isfile(p): continue
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in seen: continue
            seen.add(h); paths.append(p); labels.append(lab)
    for lab, sub in [(0, "normal"), (1, "abnormal")]:
        add(os.path.join(BASE, sub, folder), lab)
    # Kaggle PCOS: infected=abnormal(1), notinfected=normal(0); ignore their split, dedupe by md5
    for split in ["train", "test"]:
        add(f"data/ovary_pcos/data/{split}/notinfected", 0)
        add(f"data/ovary_pcos/data/{split}/infected", 1)
    y = np.array(labels)
    cache = f"data/cache_anomaly_{organ}_combined.npy"
    if os.path.exists(cache) and len(np.load(cache)) == len(paths):
        X = np.load(cache)
    else:
        keep_X, keep_y, skipped = [], [], 0
        for p, lab in zip(paths, labels):
            try:
                keep_X.append(preprocess(p)); keep_y.append(lab)
            except Exception:
                skipped += 1
        print(f"skipped unreadable: {skipped}")
        X = np.stack(keep_X); y = np.array(keep_y); np.save(cache, X)
    idx = np.arange(len(y))
    itr, ite = train_test_split(idx, test_size=0.15, random_state=42, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.176, random_state=42, stratify=y[itr])
    print(f"\n=== {organ}: total {len(y)} normal {(y==0).sum()} abnormal {(y==1).sum()} | train {len(itr)} val {len(iva)} test {len(ite)}")
    tr = DataLoader(DS(X[itr], y[itr], True), batch_size=32, shuffle=True)
    va = DataLoader(DS(X[iva], y[iva]), batch_size=32)
    te = DataLoader(DS(X[ite], y[ite]), batch_size=32)
    model = TransferModel(num_classes=2).to(DEVICE)
    counts = np.bincount(y[itr], minlength=2)
    w = torch.tensor(len(itr) / (2 * counts), dtype=torch.float).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)
    save = f"models/{organ}_anomaly.pt"
    best = -1.0
    for p in model.features.parameters(): p.requires_grad = False
    best = run_epochs(model, tr, va, crit, torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4), 3, "head", best, save)
    for p in model.features.parameters(): p.requires_grad = True
    best = run_epochs(model, tr, va, crit, torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4), 10, "finetune", best, save)
    model.load_state_dict(torch.load(save, map_location=DEVICE)); model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for xb, yb in te:
            yp += model(xb.to(DEVICE)).argmax(1).cpu().tolist(); yt += yb.tolist()
    print(f"TEST {organ} acc {accuracy_score(yt,yp):.3f} macroF1 {f1_score(yt,yp,average='macro',zero_division=0):.3f}")
    print(classification_report(yt, yp, target_names=["normal", "abnormal"], zero_division=0))
print("done")
