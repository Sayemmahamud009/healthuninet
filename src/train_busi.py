"""Train the first small BUSI classifier (benign / malignant / normal). Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/train_busi.py

Saves the best-validation model to models/busi_cnn.pt and prints
validation accuracy + macro F1 each epoch, then final test metrics.
CPU training: each epoch takes a few minutes on a laptop.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader

from dataset import BusiDataset
from model import SmallCNN

EPOCHS = 20
BATCH = 16
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def main():
    print(f"train_busi v1 | device: {DEVICE}")
    torch.manual_seed(42)

    train_ds = BusiDataset("data/busi_train.csv", augment=True)
    val_ds = BusiDataset("data/busi_val.csv")
    test_ds = BusiDataset("data/busi_test.csv")
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)
    test_dl = DataLoader(test_ds, batch_size=BATCH)
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

    model = SmallCNN(num_classes=3).to(DEVICE)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # class weights so the smaller malignant/normal classes count more
    counts = train_ds.df["label"].value_counts()
    weights = torch.tensor(
        [len(train_ds) / (3 * counts[c]) for c in ["benign", "malignant", "normal"]],
        dtype=torch.float,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    os.makedirs("models", exist_ok=True)
    best_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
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
        scheduler.step(1 - val_f1)
        print(
            f"epoch {epoch:2d}/{EPOCHS} loss {total_loss/len(train_ds):.4f} "
            f"val_acc {val_acc:.3f} val_macroF1 {val_f1:.3f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "models/busi_cnn.pt")
            print("  saved best model -> models/busi_cnn.pt")

    model.load_state_dict(torch.load("models/busi_cnn.pt", map_location=DEVICE))
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_dl)
    print(f"\nTEST acc {test_acc:.3f} macroF1 {test_f1:.3f}")
    print(classification_report(y_true, y_pred, target_names=["benign", "malignant", "normal"]))


if __name__ == "__main__":
    main()
