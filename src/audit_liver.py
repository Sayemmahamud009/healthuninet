"""Audit fatty liver dataset, extract images, patient-level split. Version: v1

Run from the project root (healthuninet/) with the venv activated:
    python src/audit_liver.py

Reads data/liver/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat
(55 patients, each with id, class, fat percentage and 10 images).
Extracts PNGs to data/liver/images/ and writes patient-level splits:
data/liver_train.csv, data/liver_val.csv, data/liver_test.csv
All images of one patient stay in one split (no leakage).
"""

import os

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

MAT = "data/liver/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat"
IMG_DIR = os.path.join("data", "liver", "images")
SEED = 42


def scalar(value):
    arr = np.asarray(value).ravel()
    return arr[0] if arr.size else value


def main():
    print("audit_liver v1")
    data = loadmat(MAT)["data"][0]
    print(f"patients: {len(data)}")
    os.makedirs(IMG_DIR, exist_ok=True)

    patients = []
    rows = []
    for rec in data:
        pid = str(scalar(rec["id"]))
        cls = scalar(rec["class"])
        fat = scalar(rec["fat"])
        images = np.asarray(rec["images"])
        label = "fatty" if str(cls).strip().lower() in ("1", "fatty", "steatosis") or (
            isinstance(cls, (int, float, np.number)) and cls == 1
        ) else "normal"
        patients.append({"patient": pid, "class_raw": cls, "fat": fat,
                         "label": label, "n_images": images.shape[-1] if images.ndim == 3 else len(images)})
        print(f"patient {pid}: class={cls} fat={fat} images shape={images.shape} -> {label}")

        if images.ndim == 3:
            # shape is (10, 434, 636): 10 frames of 434x636
            frames = [images[i, :, :] for i in range(images.shape[0])]
        else:
            frames = list(images)
        for i, frame in enumerate(frames):
            frame = np.asarray(frame)
            if frame.dtype != np.uint8:
                frame = cv2.normalize(frame.astype(np.float32), None, 0, 255,
                                      cv2.NORM_MINMAX).astype(np.uint8)
            name = f"{pid}_{i:02d}.png"
            path = os.path.join(IMG_DIR, name)
            cv2.imwrite(path, frame)
            rows.append({"image_path": path.replace("\\", "/"), "mask_path": "",
                         "organ": "liver", "label": label, "patient": pid})

    pat = pd.DataFrame(patients)
    print("\npatients by label:")
    print(pat["label"].value_counts().to_string())
    df = pd.DataFrame(rows)
    print(f"total images extracted: {len(df)}")
    print(df["label"].value_counts().to_string())

    train_pat, rest_pat = train_test_split(
        pat, test_size=0.30, stratify=pat["label"], random_state=SEED
    )
    val_pat, test_pat = train_test_split(
        rest_pat, test_size=0.50, stratify=rest_pat["label"], random_state=SEED
    )
    for name, part in [("train", train_pat), ("val", val_pat), ("test", test_pat)]:
        sub = df[df["patient"].isin(part["patient"])]
        out = os.path.join("data", f"liver_{name}.csv")
        sub.to_csv(out, index=False)
        print(f"{name}: {len(part)} patients, {len(sub)} images "
              f"{sub['label'].value_counts().to_dict()} -> {out}")
    overlap = (set(train_pat["patient"]) & set(val_pat["patient"])) | (
        set(train_pat["patient"]) & set(test_pat["patient"])
    )
    print(f"patient overlap between splits: {len(overlap)}")


if __name__ == "__main__":
    main()
