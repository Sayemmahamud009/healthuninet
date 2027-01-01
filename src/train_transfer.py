"""Transfer learning for BUSI with pretrained MobileNetV3-Small. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/train_transfer.py

First run downloads the ImageNet weights (~10 MB) - needs internet.
Two phases: (1) train only the new classifier head with the backbone
frozen, (2) fine-tune the whole network at a low learning rate.
Saves the best-validation model to models/busi_mobilenet.pt
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from dataset import BusiDataset

BATCH = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ImageNet normalization (the backbone expects it)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class TransferModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(576, num_classes),
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)  # grayscale -> 3 channels
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(x)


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
            f"val_acc {val_acc:.3f} val_macroF1 {val_f1:.3f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), "models/busi_mobilenet.pt")
            print("  saved best model -> models/busi_mobilenet.pt")
    return best_f1


def main():
    print(f"train_transfer v1 | device: {DEVICE}")
    torch.manual_seed(42)

    train_ds = BusiDataset("data/busi_train.csv", augment=True)
    val_ds = BusiDataset("data/busi_val.csv")
    test_ds = BusiDataset("data/busi_test.csv")
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH)
    test_dl = DataLoader(test_ds, batch_size=BATCH)

    model = TransferModel().to(DEVICE)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    counts = train_ds.df["label"].value_counts()
    weights = torch.tensor(
        [len(train_ds) / (3 * counts[c]) for c in ["benign", "malignant", "normal"]],
        dtype=torch.float,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    os.makedirs("models", exist_ok=True)
    best_f1 = -1.0

    # Phase 1: frozen backbone, train head only
    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1 = train_epochs(model, train_dl, val_dl, criterion, opt, 5, "head", best_f1)

    # Phase 2: fine-tune everything at low LR
    for p in model.features.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_f1 = train_epochs(model, train_dl, val_dl, criterion, opt, 15, "finetune", best_f1)

    model.load_state_dict(torch.load("models/busi_mobilenet.pt", map_location=DEVICE))
    test_acc, test_f1, y_true, y_pred = evaluate(model, test_dl)
    print(f"\nTEST acc {test_acc:.3f} macroF1 {test_f1:.3f}")
    print(classification_report(y_true, y_pred, target_names=["benign", "malignant", "normal"]))


if __name__ == "__main__":
    main()
