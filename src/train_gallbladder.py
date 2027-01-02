"""Gallbladder disease classifier from UIdataGB. Version: train_gallbladder v1

Design decisions (read before running):
- UIdataGB has NO normal class: its 9 classes are diseases plus
  "abdomen and retroperitoneum". That last class is not a gallbladder
  disease, so it is excluded here, leaving 8 disease classes.
- Samorita normal gallbladder images are NOT mixed into training.
  Normal would then come only from Bangladesh (Samorita) and abnormal
  only from Iraq (UIdataGB), so the model could learn the source/style
  instead of disease. Samorita normals are used afterwards as an
  external check only (see the note printed at the end).
- Patient IDs are not provided and the dataset authors augmented the
  images, so near-duplicates may sit across train/test. This is an
  image-level split: expect an inflated score (published 99% claims on
  this dataset carry the same warning). Report it with that caveat,
  exactly like the ovary PCOS result.

Run after audit_gallbladder.py, from the healthuninet folder:
    python src\\train_gallbladder.py --discover-only   (check classes first)
    python src\\train_gallbladder.py                   (train; Kaggle GPU better)
"""
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

print("train_gallbladder v1 (8 disease classes, no Samorita normal in training)")
ROOT = os.environ.get("GALLBLADDER_ROOT", "data/gallbladder")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
EXCLUDE_WORDS = ("abdomen", "retroperitoneum")


def discover(root):
    """Leaf folders with images -> {class_name: [paths]}."""
    classes = defaultdict(list)
    for dp, _, files in os.walk(root):
        imgs = [os.path.join(dp, f) for f in sorted(files)
                if f.lower().endswith(IMG_EXTS)]
        if imgs:
            name = os.path.basename(dp).strip()
            classes[name].extend(imgs)
    return dict(classes)


def main():
    if not os.path.isdir(ROOT):
        print(f"root not found: {ROOT} -- extract the download there first")
        return
    classes = discover(ROOT)
    kept, excluded = {}, {}
    for name, paths in sorted(classes.items()):
        if any(w in name.lower() for w in EXCLUDE_WORDS):
            excluded[name] = paths
        else:
            kept[name] = paths
    for name, paths in excluded.items():
        print(f"EXCLUDED (not a gallbladder disease): {name}  {len(paths)}")
    for name, paths in kept.items():
        print(f"class: {name}  {len(paths)}")
    if "--discover-only" in sys.argv:
        print(f"discover-only: {len(kept)} classes, "
              f"{sum(len(p) for p in kept.values())} images. "
              "If a class above is wrong, stop and send a screenshot.")
        return
    if len(kept) < 2:
        print("Fewer than 2 classes found -- send the audit screenshot first.")
        return

    # Exact-duplicate removal; a duplicate with two different labels is
    # dropped entirely (same rule as the BUSI audit).
    names = sorted(kept)
    label_of = {n: i for i, n in enumerate(names)}
    seen, paths, labels, conflicts = {}, [], [], 0
    for name in names:
        for p in kept[name]:
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h in seen:
                if seen[h] != label_of[name]:
                    conflicts += 1
                continue
            seen[h] = label_of[name]
            paths.append(p)
            labels.append(label_of[name])
    print(f"after exact-dedup: {len(paths)} images, "
          f"{conflicts} cross-label duplicates skipped")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset
    from preprocess import preprocess
    from train_transfer import TransferModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    cache = "data/cache_gallbladder.npy"
    y = np.array(labels)
    if os.path.exists(cache) and len(np.load(cache)) == len(paths):
        X = np.load(cache)
    else:
        keep_X, keep_y, skipped = [], [], 0
        for p, lab in zip(paths, labels):
            try:
                keep_X.append(preprocess(p))
                keep_y.append(lab)
            except Exception:
                skipped += 1
        print(f"skipped unreadable: {skipped}")
        X = np.stack(keep_X)
        y = np.array(keep_y)
        np.save(cache, X)

    idx = np.arange(len(y))
    itr, ite = train_test_split(idx, test_size=0.15, random_state=42, stratify=y)
    itr, iva = train_test_split(itr, test_size=0.176, random_state=42, stratify=y[itr])
    print(f"train {len(itr)} val {len(iva)} test {len(ite)} | classes {names}")

    class DS(Dataset):
        def __init__(self, X, y, aug=False):
            self.X, self.y, self.aug = X, y, aug

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            x = torch.from_numpy(self.X[i]).float() / 255.0
            x = x.unsqueeze(0)
            if self.aug:
                if torch.rand(()) < 0.5:
                    x = torch.flip(x, [2])
                if torch.rand(()) < 0.5:
                    x = torch.flip(x, [1])
                # phone-photo simulation, same as train_anomaly
                x = torch.clamp(x * (0.85 + 0.3 * torch.rand(()))
                                + (torch.rand(()) - 0.5) * 0.1, 0, 1)
                if torch.rand(()) < 0.2:
                    x = torch.clamp(x + torch.randn_like(x) * 0.02, 0, 1)
            return x, int(self.y[i])

    def run_epochs(model, tr, va, crit, opt, epochs, phase, best, save):
        for ep in range(1, epochs + 1):
            model.train()
            tot = 0.0
            for xb, yb in tr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            model.eval()
            yt, yp = [], []
            with torch.no_grad():
                for xb, yb in va:
                    yp += model(xb.to(device)).argmax(1).cpu().tolist()
                    yt += yb.tolist()
            f1 = f1_score(yt, yp, average="macro", zero_division=0)
            print(f"{phase} epoch {ep} loss {tot / len(tr.dataset):.4f} "
                  f"val acc {accuracy_score(yt, yp):.3f} macroF1 {f1:.3f}")
            if f1 > best:
                best = f1
                torch.save(model.state_dict(), save)
                print("  saved best")
        return best

    tr = DataLoader(DS(X[itr], y[itr], True), batch_size=32, shuffle=True)
    va = DataLoader(DS(X[iva], y[iva]), batch_size=32)
    te = DataLoader(DS(X[ite], y[ite]), batch_size=32)
    model = TransferModel(num_classes=len(names)).to(device)
    counts = np.bincount(y[itr], minlength=len(names))
    w = torch.tensor(len(itr) / (len(names) * counts), dtype=torch.float).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    save = "models/gallbladder_disease.pt"
    os.makedirs("models", exist_ok=True)
    best = -1.0
    for p in model.features.parameters():
        p.requires_grad = False
    best = run_epochs(model, tr, va, crit,
                      torch.optim.AdamW(model.classifier.parameters(),
                                        lr=1e-3, weight_decay=1e-4),
                      3, "head", best, save)
    for p in model.features.parameters():
        p.requires_grad = True
    best = run_epochs(model, tr, va, crit,
                      torch.optim.AdamW(model.parameters(),
                                        lr=1e-4, weight_decay=1e-4),
                      10, "finetune", best, save)
    with open("models/gallbladder_classes.json", "w") as f:
        json.dump(names, f)
    model.load_state_dict(torch.load(save, map_location=device))
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for xb, yb in te:
            yp += model(xb.to(device)).argmax(1).cpu().tolist()
            yt += yb.tolist()
    print(f"TEST gallbladder acc {accuracy_score(yt, yp):.3f} "
          f"macroF1 {f1_score(yt, yp, average='macro', zero_division=0):.3f}")
    print(classification_report(yt, yp, target_names=names, zero_division=0))
    print("CAVEAT: image-level split, no patient IDs, author-augmented "
          "near-duplicates may inflate this score.")
    print("NEXT external check: run Samorita normal gallbladder images "
          "through this model -- a normal gallbladder must not come out "
          "as a confident disease. Send the TEST screenshot first.")
    print("done")


if __name__ == "__main__":
    main()
