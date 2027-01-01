"""Preprocessing for HealthUniNet ultrasound images.

Pipeline (from the proposal):
1. ROI crop   - find the ultrasound fan/sector and crop away text, calipers
                and black borders using contour detection.
2. CLAHE      - contrast-limited adaptive histogram equalization to normalize
                brightness/contrast across scanners.
3. Bilateral  - edge-preserving smoothing to reduce speckle noise while
   filter       keeping lesion boundaries sharp.
4. Resize     - to a fixed square size for the model.

Run a visual check from the project root (healthuninet/):
    python src/preprocess.py

It saves results/preprocess_check.png showing original vs processed
examples from each BUSI class, so you can eyeball that the crop does not
cut off lesions.
"""

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMG_SIZE = 256


def roi_box(gray):
    """Bounding box (x, y, w, h) of the largest bright contour, or None.

    A median blur plus morphological opening removes thin bright text
    (e.g. "LEFT BREAST") and caliper marks before contour detection, so
    the box follows the tissue region instead of the annotations.
    """
    blurred = cv2.medianBlur(gray, 5)
    _, thresh = cv2.threshold(blurred, 25, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    if w < 50 or h < 50:  # contour too small to trust
        return None
    return x, y, w, h


def roi_crop(gray):
    """Crop to the largest bright contour (the ultrasound sector)."""
    box = roi_box(gray)
    if box is None:
        return gray
    x, y, w, h = box
    return gray[y : y + h, x : x + w]


def remove_text(gray):
    """Inpaint bright annotation text (e.g. "LEFT BREAST", caliper labels).

    Text strokes are small, very bright connected components; tissue is
    larger and dimmer. Components that look like characters are masked
    and filled in from their surroundings.
    """
    _, bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    text_mask = np.zeros_like(gray)
    img_h, img_w = gray.shape
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if 10 <= area <= 2000 and h <= 0.08 * img_h and w <= 0.25 * img_w:
            text_mask[labels == i] = 255
    if text_mask.any():
        text_mask = cv2.dilate(text_mask, np.ones((3, 3), np.uint8))
        gray = cv2.inpaint(gray, text_mask, 3, cv2.INPAINT_TELEA)
    return gray


def preprocess(path, size=IMG_SIZE):
    """Load one image and return the processed grayscale array (size x size)."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    gray = roi_crop(gray)
    gray = remove_text(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray


def preprocess_mask(mask_path, image_path, size=IMG_SIZE):
    """Crop a mask with the same ROI box as its image, then resize.

    The crop box comes from the image (not the mask) so image and mask
    stay aligned pixel-for-pixel.
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros((size, size), dtype=np.uint8)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    box = roi_box(image) if image is not None else None
    if box is not None:
        x, y, w, h = box
        mask = mask[y : y + h, x : x + w]
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def main():
    df = pd.read_csv(os.path.join("data", "busi_metadata.csv"))
    os.makedirs("results", exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for row, label in enumerate(["benign", "malignant", "normal"]):
        sample = df[df["label"] == label].iloc[0]
        original = cv2.imread(sample["image_path"], cv2.IMREAD_GRAYSCALE)
        processed = preprocess(sample["image_path"])
        mask = preprocess_mask(sample["mask_path"], sample["image_path"])

        axes[row][0].imshow(original, cmap="gray")
        axes[row][0].set_title(f"{label} - original")
        axes[row][1].imshow(processed, cmap="gray")
        axes[row][1].set_title(f"{label} - processed")
        overlay = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array([255, 0, 0])).astype(
            np.uint8
        )
        axes[row][2].imshow(overlay)
        axes[row][2].set_title(f"{label} - mask overlay")
        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    out = os.path.join("results", "preprocess_check.png")
    plt.savefig(out, dpi=120)
    print(f"Saved {out} - open it and check the crops look right.")


if __name__ == "__main__":
    main()
