"""Predict one ultrasound image with the trained BUSI model. Version: v1

Usage (from the project root, venv activated):
    python src/predict.py "data/busi/Dataset_BUSI_with_GT/malignant/malignant (1).png"

With no argument it picks the first test image and also shows the
true label, so you can check the prediction.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import pandas as pd
import torch

from model import SmallCNN
from preprocess import preprocess

CLASSES = ["benign", "malignant", "normal"]
CONFIDENCE_THRESHOLD = 0.65  # below this: flag for manual review (proposal)


def predict(image_path):
    model = SmallCNN(num_classes=3)
    model.load_state_dict(torch.load("models/busi_cnn.pt", map_location="cpu"))
    model.eval()

    img = preprocess(image_path)
    x = torch.from_numpy(img).float() / 255.0
    x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, 256, 256)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return probs


def main():
    print("predict v1")
    true_label = None
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        test = pd.read_csv("data/busi_test.csv")
        row = test.iloc[0]
        image_path, true_label = row["image_path"], row["label"]

    probs = predict(image_path)
    best = int(probs.argmax())
    print(f"image: {image_path}")
    if true_label:
        print(f"true label: {true_label}")
    for name, p in zip(CLASSES, probs.tolist()):
        bar = "#" * int(p * 40)
        print(f"  {name:10s} {p:.3f} {bar}")
    print(f"prediction: {CLASSES[best]} (confidence {probs[best]:.3f})")
    if probs[best] < CONFIDENCE_THRESHOLD:
        print("LOW CONFIDENCE -> flag for manual review")
    else:
        print("confidence OK")


if __name__ == "__main__":
    main()
