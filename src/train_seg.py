"""train_seg v2 (fixed mask order) - small U-Net lesion segmentation (breast BUSI + thyroid TN3K masks).
Run from project root:  python src/train_seg.py
"""
import os, sys
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from preprocess import preprocess, preprocess_mask

print("train_seg v2 (fixed mask order) (small U-Net, breast+thyroid) | device: cpu")
torch.manual_seed(42); np.random.seed(42)

def load_split(name):
    frames = []
    for organ, f in [("breast", f"data/busi_{name}.csv"), ("thyroid", f"data/tn3k_{name}.csv")]:
        df = pd.read_csv(f); df["organ"] = organ; frames.append(df)
    return pd.concat(frames, ignore_index=True)

def build_cache(df, tag):
    img_f, msk_f = f"data/cache_seg_{tag}_img.npy", f"data/cache_seg_{tag}_msk.npy"
    if os.path.exists(img_f) and os.path.exists(msk_f):
        return np.load(img_f), np.load(msk_f)
    imgs, msks = [], []
    for i, row in df.iterrows():
        imgs.append(preprocess(row["image_path"]))
        msks.append(preprocess_mask(row["mask_path"], row["image_path"]))
        if len(imgs) % 500 == 0: print(f"  {tag} cached {len(imgs)}/{len(df)}")
    imgs = np.stack(imgs).astype(np.uint8); msks = np.stack(msks).astype(np.uint8)
    np.save(img_f, imgs); np.save(msk_f, msks)
    return imgs, msks

class SegDataset(Dataset):
    def __init__(self, imgs, msks, train=False):
        self.imgs, self.msks, self.train = imgs, msks, train
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        img, msk = self.imgs[i], self.msks[i]
        if self.train:
            if np.random.rand() < 0.5: img, msk = img[:, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5: img, msk = img[::-1, :], msk[::-1, :]
        x = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(np.ascontiguousarray(msk)).float().unsqueeze(0) / 255.0
        return x, y

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class SmallUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e1 = Block(1, base); self.e2 = Block(base, base*2)
        self.e3 = Block(base*2, base*4); self.e4 = Block(base*4, base*8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.d3 = Block(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.d2 = Block(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.d1 = Block(base*2, base)
        self.out = nn.Conv2d(base, 1, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)

def dice_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1,2,3)); union = p.sum(dim=(1,2,3)) + y.sum(dim=(1,2,3))
    return (1 - (2*inter + 1) / (union + 1)).mean()

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); dices, ious = [], []
    for x, y in loader:
        pred = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (pred * y).sum(dim=(1,2,3))
        union = pred.sum(dim=(1,2,3)) + y.sum(dim=(1,2,3)) - inter
        dices += ((2*inter + 1) / (pred.sum(dim=(1,2,3)) + y.sum(dim=(1,2,3)) + 1)).tolist()
        ious += ((inter + 1) / (union + 1)).tolist()
    return float(np.mean(dices)), float(np.mean(ious))

def main():
    data = {}
    for name in ["train", "val", "test"]:
        df = load_split(name)
        imgs, msks = build_cache(df, name)
        print(f"{name}: {len(df)} (breast {(df.organ=='breast').sum()}, thyroid {(df.organ=='thyroid').sum()})")
        data[name] = (imgs, msks)
    loaders = {
        "train": DataLoader(SegDataset(*data["train"], train=True), batch_size=16, shuffle=True),
        "val": DataLoader(SegDataset(*data["val"]), batch_size=16),
        "test": DataLoader(SegDataset(*data["test"]), batch_size=16),
    }
    model = SmallUNet(base=32)
    print("params:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
    best = 0.0
    for epoch in range(1, 21):
        model.train(); total = 0.0
        for x, y in loaders["train"]:
            opt.zero_grad(); logits = model(x)
            loss = bce(logits, y) + dice_loss(logits, y)
            loss.backward(); opt.step(); total += loss.item() * len(x)
        vd, vi = evaluate(model, loaders["val"])
        print(f"epoch {epoch}/20 loss {total/len(data['train'][0]):.4f} val_dice {vd:.3f} val_iou {vi:.3f}")
        if vd > best:
            best = vd; torch.save(model.state_dict(), "models/seg_unet.pt")
            print("  saved best model -> models/seg_unet.pt")
    model.load_state_dict(torch.load("models/seg_unet.pt"))
    td, ti = evaluate(model, loaders["test"])
    print(f"\nTEST dice {td:.3f} iou {ti:.3f}")

if __name__ == "__main__":
    main()
