"""Train organ classifier (breast vs thyroid vs liver). Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/train_organ.py

Combines BUSI (breast) and TN3K (thyroid) splits. Same MobileNetV3
transfer recipe. Saves best-validation model to models/organ8_mobilenet.pt
Labels: 0 = breast, 1 = thyroid, 2 = liver.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

from preprocess import preprocess
from train_transfer import TransferModel

BATCH = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_cached(csv_path, cache_path):
    df = pd.read_csv(csv_path)
    if os.path.exists(cache_path):
        images = np.load(cache_path)
        if len(images) == len(df):
            return df, images
    print(f"preprocessing {len(df)} images -> {cache_path} (first run only)")
    images = np.stack([preprocess(p) for p in df["image_path"]])
    np.save(cache_path, images)
    return df, images


def organ_split(split):
    breast_df, breast_imgs = load_cached(
        f"data/busi_{split}.csv", f"data/cache_busi_{split}.npy"
    )
    thyroid_df, thyroid_imgs = load_cached(
        f"data/tn3k_{split}.csv", f"data/cache_tn3k_{split}.npy"
    )
    liver_df, liver_imgs = load_cached(
        f"data/liver_{split}.csv", f"data/cache_liver_{split}.npy"
    )
    kidney_df, kidney_imgs = load_cached(
        f"data/kidney_{split}.csv", f"data/cache_kidney_{split}.npy"
    )
    # BUS-BRA breast images (same split proportions, preprocessed, cached)
    from sklearn.model_selection import train_test_split
    bdf = pd.read_csv("data/busbra/BUSBRA/bus_data.csv")
    btr, bte = train_test_split(bdf, test_size=0.15, random_state=42, stratify=bdf["Pathology"])
    btr, bva = train_test_split(btr, test_size=0.176, random_state=42, stratify=btr["Pathology"])
    bpart = {"train": btr, "val": bva, "test": bte}[split]
    bcache = f"data/cache_busbra_{split}.npy"
    if os.path.exists(bcache) and len(np.load(bcache)) == len(bpart):
        busbra_imgs = np.load(bcache)
    else:
        busbra_imgs = np.stack([preprocess(f"data/busbra/BUSBRA/Images/{i}.png") for i in bpart["ID"]])
        np.save(bcache, busbra_imgs)
    breast_imgs = np.concatenate([breast_imgs, busbra_imgs])
    # Samorita Bangladeshi liver/kidney (unique by md5, stratified split seed 42)
    import hashlib
    from sklearn.model_selection import train_test_split as _tts
    base = "data/samorita/dataset publish"
    seen = set(); sam = []
    for coll in ["organ_classification_1", "organ_classification_2"]:
        for folder, lab in [("Liver", 2), ("Kidney", 3), ("GB", 4), ("Spleen", 5), ("Pancreas", 6), ("Ovaries", 7)]:
            d = os.path.join(base, coll, folder)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if not os.path.isfile(p):
                    continue
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                if h in seen:
                    continue
                seen.add(h); sam.append((p, lab))
    for _split in ["train", "test"]:
        for _sub in ["infected", "notinfected"]:
            _d = f"data/ovary_pcos/data/{_split}/{_sub}"
            if not os.path.isdir(_d):
                continue
            for _f in sorted(os.listdir(_d)):
                _p = os.path.join(_d, _f)
                if not os.path.isfile(_p):
                    continue
                _h = hashlib.md5(open(_p, "rb").read()).hexdigest()
                if _h in seen:
                    continue
                seen.add(_h); sam.append((_p, 7))

    # UIdataGB gallbladder disease images (label 4), capped per class so
    # gallbladder does not dominate the organ model
    import random as _rnd
    _gb_root = "data/gallbladder"
    if os.path.isdir(_gb_root):
        for _folder in sorted(os.listdir(_gb_root)):
            _d = os.path.join(_gb_root, _folder)
            if not os.path.isdir(_d) or "abdomen" in _folder.lower():
                continue
            _files = sorted(os.listdir(_d))
            _rnd.Random(42).shuffle(_files)
            for _f in _files[:150]:
                _p = os.path.join(_d, _f)
                if not os.path.isfile(_p):
                    continue
                _h = hashlib.md5(open(_p, "rb").read()).hexdigest()
                if _h in seen:
                    continue
                seen.add(_h); sam.append((_p, 4))
    sam_paths = [p for p, _ in sam]; sam_y = np.array([l for _, l in sam])
    idx = np.arange(len(sam))
    itr, ite = _tts(idx, test_size=0.15, random_state=42, stratify=sam_y)
    itr, iva = _tts(itr, test_size=0.176, random_state=42, stratify=sam_y[itr])
    spart = {"train": itr, "val": iva, "test": ite}[split]
    scache = f"data/cache_samorita9_{split}.npy"
    if os.path.exists(scache) and len(np.load(scache)) == len(spart):
        sam_imgs = np.load(scache)
        sam_labels = sam_y[spart]
    else:
        _imgs, _labs = [], []
        for i in spart:
            try:
                _imgs.append(preprocess(sam_paths[i])); _labs.append(sam_y[i])
            except Exception:
                pass
        sam_imgs = np.stack(_imgs); sam_labels = np.array(_labs)
        np.save(scache, sam_imgs)
    images = np.concatenate([breast_imgs, thyroid_imgs, liver_imgs, kidney_imgs, sam_imgs])
    labels = np.concatenate(
        [
            np.zeros(len(breast_imgs), dtype=int),
            np.ones(len(thyroid_df), dtype=int),
            np.full(len(liver_df), 2, dtype=int),
            np.full(len(kidney_df), 3, dtype=int),
            sam_labels,
        ]
    )
    print(
        f"{split}: breast {len(breast_imgs)} + thyroid {len(thyroid_df)} "
        f"+ liver {len(liver_df)} + kidney {len(kidney_df)} "
        f"+ samorita {len(sam_labels)} (liver {int((sam_labels==2).sum())} kidney {int((sam_labels==3).sum())}) = {len(labels)}"
    )
    return images, labels


class OrganDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.images[idx]).float() / 255.0
        x = x.unsqueeze(0)
        if self.augment:
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=[2])
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=[1])
            x = torch.clamp(x * (0.8 + 0.4 * torch.rand(())) + 0.05 * torch.randn(()), 0, 1)
            if torch.rand(()) < 0.5:  # gaussian noise (mobile photo)
                x = torch.clamp(x + 0.03 * torch.randn_like(x), 0, 1)
            if torch.rand(()) < 0.5:  # small rotation
                ang = float((torch.rand(()) - 0.5) * 0.35)
                th = torch.tensor([[float(torch.cos(torch.tensor(ang))), -float(torch.sin(torch.tensor(ang))), 0.0],
                                   [float(torch.sin(torch.tensor(ang))), float(torch.cos(torch.tensor(ang))), 0.0]])
                grid = torch.nn.functional.affine_grid(th.unsqueeze(0), [1, 1, 256, 256], align_corners=False)
                x = torch.nn.functional.grid_sample(x.unsqueeze(0), grid, align_corners=False)[0]
        return x, int(self.labels[idx])


def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            y_pred.extend(model(x.to(DEVICE)).argmax(1).cpu().tolist())
            y_true.extend(y.tolist())
    return (
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
        y_true,
        y_pred,
    )


def train_epochs(model, train_dl, val_dl, criterion, optimizer, epochs, phase, best_f1):
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        val_acc, val_f1, _, _ = evaluate(model, val_dl)
        print(
            f"[{phase}] epoch {epoch}/{epochs} loss {total/len(train_dl.dataset):.4f} "
            f"val_acc {val_acc:.3f} val_macroF1 {val_f1:.3f}",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "models/organ8_mobilenet.pt")
            print("  saved best model -> models/organ8_mobilenet.pt")
    return best_f1


def main():
    print(f"train_organ v9 (8 organs + PCOS ovary + UIdataGB gallbladder) | device: {DEVICE}")
    torch.manual_seed(42)

    train_imgs, train_labels = organ_split("train")
    val_imgs, val_labels = organ_split("val")
    test_imgs, test_labels = organ_split("test")

    train_dl = DataLoader(
        OrganDataset(train_imgs, train_labels, augment=True), batch_size=BATCH, shuffle=True
    )
    val_dl = DataLoader(OrganDataset(val_imgs, val_labels), batch_size=BATCH)
    test_dl = DataLoader(OrganDataset(test_imgs, test_labels), batch_size=BATCH)

    model = TransferModel(num_classes=8).to(DEVICE)
    counts = np.bincount(train_labels)
    weights = torch.tensor(
        len(train_labels) / (8 * counts), dtype=torch.float
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    os.makedirs("models", exist_ok=True)
    best_f1 = -1.0

    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1 = train_epochs(model, train_dl, val_dl, criterion, opt, 3, "head", best_f1)

    for p in model.features.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_f1 = train_epochs(model, train_dl, val_dl, criterion, opt, 7, "finetune", best_f1)

    model.load_state_dict(torch.load("models/organ8_mobilenet.pt", map_location=DEVICE))
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_dl)
    print(f"\nTEST acc {test_acc:.3f} macroF1 {test_f1:.3f}")
    print(classification_report(y_true, y_pred, target_names=["breast", "thyroid", "liver", "kidney", "gallbladder", "spleen", "pancreas", "ovary"]))


if __name__ == "__main__":
    main()
