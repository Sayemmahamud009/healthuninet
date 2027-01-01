"""Grad-CAM heatmap for the MobileNet BUSI model. Version: v1

Usage (from the project root, venv activated):
    python src/gradcam.py
    python src/gradcam.py "data/busi/Dataset_BUSI_with_GT/malignant/malignant (1).png"

With no argument it uses the first test image. Saves
results/gradcam_check.png: original | processed | heatmap overlay,
with the true label and prediction in the title.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from preprocess import preprocess
from train_transfer import TransferModel

CLASSES = ["benign", "malignant", "normal"]


def gradcam(model, x, class_idx):
    """Return a 256x256 heatmap (0..1) for the given class."""
    activations = {}
    gradients = {}

    target_layer = model.features[-1]

    def fwd_hook(module, inp, out):
        activations["value"] = out

    def bwd_hook(module, grad_in, grad_out):
        gradients["value"] = grad_out[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(x)
    score = logits[0, class_idx]
    score.backward()

    h1.remove()
    h2.remove()

    acts = activations["value"].detach()[0]      # (C, h, w)
    grads = gradients["value"].detach()[0]       # (C, h, w)
    weights = grads.mean(dim=(1, 2))             # (C,) channel importance
    cam = torch.relu((weights[:, None, None] * acts).sum(dim=0)).numpy()
    cam = cv2.resize(cam, (256, 256))
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, logits.detach()


def main():
    print("gradcam v1")
    true_label = None
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        test = pd.read_csv("data/busi_test.csv")
        row = test.iloc[0]
        image_path, true_label = row["image_path"], row["label"]

    model = TransferModel()
    model.load_state_dict(torch.load("models/busi_mobilenet.pt", map_location="cpu"))
    model.eval()

    processed = preprocess(image_path)
    x = torch.from_numpy(processed).float() / 255.0
    x = x.unsqueeze(0).unsqueeze(0)
    x.requires_grad_(True)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = int(probs.argmax())
    cam, _ = gradcam(model, x, pred)

    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base, 0.6, heatmap, 0.4, 0)

    original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("original")
    axes[1].imshow(processed, cmap="gray")
    axes[1].set_title("processed")
    axes[2].imshow(overlay)
    title = f"Grad-CAM: {CLASSES[pred]} ({probs[pred]:.2f})"
    if true_label:
        title += f" | true: {true_label}"
    axes[2].set_title(title)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", "gradcam_check.png")
    plt.savefig(out, dpi=120)
    print(f"image: {image_path}")
    if true_label:
        print(f"true label: {true_label}")
    print(f"prediction: {CLASSES[pred]} (confidence {probs[pred]:.3f})")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
