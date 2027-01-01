"""Train thyroid classifier (benign/malignant) on TN3K. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/train_thyroid.py

Same recipe as the BUSI transfer model: pretrained MobileNetV3-Small,
head phase then finetune phase. Preprocessed images are cached to
data/cache_kidney_*.npy on first run so later epochs are fast on CPU.
Saves the best-validation model to models/kidney_mobilenet.pt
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
LABELS = {"healthy": 0, "pathological": 1}


def load_cached(csv_path, cache_path):
    df = pd.read_csv(csv_path)
    if os.path.exists(cache_path):
        images = np.load(cache_path)
        if len(images) == len(df):
            print(f"loaded cache {cache_path} {images.shape}")
            return df, images
    print(f"preprocessing {len(df)} images -> {cache_path} (first run only)")
    images = np.stack([preprocess(p) for p in df["image_path"]])
    np.save(cache_path, images)
    return df, images


class CachedDataset(Dataset):
    def __init__(self, df, images, augment=False):
        self.labels = [LABELS[x] for x in df["label"]]
        self.images = images
        self.augment = augment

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
            x = torch.clamp(x * (0.9 + 0.2 * torch.rand(())) + 0.05 * torch.randn(()), 0, 1)
        return x, self.labels[idx]


def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(DEVICE))
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(y.tolist())
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, f1, y_true, y_pred


def train_epochs(model, train_dl, val_dl, criterion, optimizer, epochs, phase, best_f1):
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        val_acc, val_f1, _, _ = evaluate(model, val_dl)
        print(
            f"[{phase}] epoch {epoch}/{epochs} loss {total_loss/len(train_dl.dataset):.4f} "
            f"val_acc {val_acc:.3f} val_macroF1 {val_f1:.3f}",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "models/kidney_mobilenet.pt")
            print("  saved best model -> models/kidney_mobilenet.pt")
    return best_f1


def main():
    print(f"train_kidney v1 | device: {DEVICE}")
    torch.manual_seed(42)

    train_df, train_imgs = load_cached("data/kidney_train.csv", "data/cache_kidney_train.npy")
    val_df, val_imgs = load_cached("data/kidney_val.csv", "data/cache_kidney_val.npy")
    test_df, test_imgs = load_cached("data/kidney_test.csv", "data/cache_kidney_test.npy")

    train_ds = CachedDataset(train_df, train_imgs, augment=True)
    val_ds = CachedDataset(val_df, val_imgs)
    test_ds = CachedDataset(test_df, test_imgs)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)
    test_dl = DataLoader(test_ds, batch_size=BATCH)
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

    model = TransferModel(num_classes=2).to(DEVICE)
    counts = train_df["label"].value_counts()
    weights = torch.tensor(
        [len(train_df) / (2 * counts[c]) for c in ["healthy", "pathological"]],
        dtype=torch.float,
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
    best_f1 = train_epochs(model, train_dl, val_dl, criterion, opt, 10, "finetune", best_f1)

    model.load_state_dict(torch.load("models/kidney_mobilenet.pt", map_location=DEVICE))
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_dl)
    print(f"\nTEST acc {test_acc:.3f} macroF1 {test_f1:.3f}")
    print(classification_report(y_true, y_pred, target_names=["healthy", "pathological"]))


if __name__ == "__main__":
    main()
