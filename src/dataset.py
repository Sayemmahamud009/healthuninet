"""PyTorch dataset for BUSI classification. Version: v1"""

import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocess import preprocess

LABELS = {"benign": 0, "malignant": 1, "normal": 2}


class BusiDataset(Dataset):
    def __init__(self, csv_path, augment=False):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = preprocess(row["image_path"])  # 256x256 grayscale
        x = torch.from_numpy(img).float() / 255.0
        x = x.unsqueeze(0)  # (1, 256, 256)
        if self.augment:
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=[2])  # horizontal flip
            if torch.rand(()) < 0.5:
                x = torch.flip(x, dims=[1])  # vertical flip
            # small brightness/contrast jitter
            x = torch.clamp(x * (0.9 + 0.2 * torch.rand(())) + 0.05 * torch.randn(()), 0, 1)
        y = LABELS[row["label"]]
        return x, y
