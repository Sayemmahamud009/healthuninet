"""HealthUniNet app v24 - organ routing + disease + Grad-CAM + segmentation
mask with lesion size + structured report with closed-loop verification
+ PDF report download.

Run from the project root (healthuninet/) with the venv activated:
    streamlit run app/app.py

Needs models/seg_unet.pt (downloaded from Kaggle) for the segmentation
mask. Without it the app still runs and simply skips the mask, so the
report is generated without a lesion size.
Research prototype only - not a diagnostic device.
"""

import os
import sys
import tempfile
import textwrap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn

from gradcam import gradcam
from preprocess import preprocess
from report import generate_report, verify_report, render_text_bn
import re as _re
FINDINGS_ALL = ["benign", "malignant", "normal", "fatty", "healthy", "pathological", "abnormal"]
VERIFIER_ORGANS = ["breast", "thyroid", "liver", "kidney", "ovary"]
class _Verifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True)
        self.organ_head = nn.Linear(256, len(VERIFIER_ORGANS))
        self.find_head = nn.Linear(256, len(FINDINGS_ALL))
    def forward(self, x):
        _, h = self.gru(self.emb(x)); h = torch.cat([h[0], h[1]], 1)
        return self.organ_head(h), self.find_head(h)
@st.cache_resource
def _load_verifier():
    if not os.path.exists("models/verifier_bigru.pt"):
        return None, None
    ck = torch.load("models/verifier_bigru.pt", map_location="cpu")
    m = _Verifier(len(ck["vocab"])); m.load_state_dict(ck["state"]); m.eval()
    return m, ck["vocab"]
def learned_verify(text):
    m, vocab = _load_verifier()
    if m is None:
        return None
    ids = [vocab.get(w, 1) for w in _re.findall(r"[a-z]+", text.lower())][:80]
    ids = ids + [0] * (80 - len(ids))
    with torch.no_grad():
        po, pf = m(torch.tensor([ids]))
    return VERIFIER_ORGANS[int(po.argmax(1))], FINDINGS_ALL[int(pf.argmax(1))]
from train_transfer import TransferModel
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class EfficientNetModel(nn.Module):
    """EfficientNet-B0 disease classifier (breast/thyroid upgrade, app v24).
    Same interface as TransferModel: .features for Grad-CAM, grayscale in."""
    def __init__(self, num_classes):
        super().__init__()
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = m.features
        self.avgpool = m.avgpool
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(1280, num_classes))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = (x - _MEAN.to(x.device)) / _STD.to(x.device)
        return self.classifier(self.avgpool(self.features(x)))


# organs upgraded to EfficientNet-B0 (baseline comparison 2027-01-02);
# weights are the baseline checkpoints downloaded from Kaggle
EFFICIENTNET_ORGANS = {
    "breast": "models/baseline_efficientnet_b0_breast.pt",
    "thyroid": "models/baseline_efficientnet_b0_thyroid.pt",
}

ORGANS = ["breast", "thyroid", "liver", "kidney", "gallbladder", "spleen", "pancreas", "ovary"]
DISEASES = {
    "breast": (["benign", "malignant", "normal"], "models/busi_combined.pt", 3),
    "thyroid": (["benign", "malignant"], "models/thyroid_combined.pt", 2),
    "liver": (["normal", "fatty"], "models/liver_mobilenet.pt", 2),
    "kidney": (["healthy", "pathological"], "models/kidney_mobilenet.pt", 2),
    "ovary": (["normal", "abnormal"], "models/ovary_anomaly.pt", 2),
    "gallbladder": (["gallstones", "cholecystitis",
                     "membranous/gangrenous cholecystitis", "perforation",
                     "polyps/cholesterol crystals", "adenomyomatosis",
                     "carcinoma", "gallbladder wall thickening"],
                    "models/gallbladder_disease.pt", 8),
}
# The segmentation model was trained on breast (BUSI) + thyroid (TN3K)
# masks only, so it is not applied to liver images.
SEG_ORGANS = ("breast", "thyroid", "kidney")
SEG_MODEL_PATH = "models/seg_unet.pt"
CONFIDENCE_THRESHOLD = 0.65


# --- Segmentation model: identical architecture to the Kaggle notebook ---
class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e1 = Block(1, base)
        self.e2 = Block(base, base * 2)
        self.e3 = Block(base * 2, base * 4)
        self.e4 = Block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = Block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = Block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = Block(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


@st.cache_resource
def load_models():
    organ_model = TransferModel(num_classes=8)
    organ_model.load_state_dict(
        torch.load("models/organ8_mobilenet.pt", map_location="cpu")
    )
    organ_model.eval()
    disease_models = {}
    for organ, (_, path, num_classes) in DISEASES.items():
        eff_path = EFFICIENTNET_ORGANS.get(organ)
        if eff_path and os.path.exists(eff_path):
            m = EfficientNetModel(num_classes=num_classes)
            m.load_state_dict(torch.load(eff_path, map_location="cpu"),
                              strict=False)
        else:
            m = TransferModel(num_classes=num_classes)
            m.load_state_dict(torch.load(path, map_location="cpu"),
                              strict=False)
        m.eval()
        disease_models[organ] = m
    seg_models = {}
    for key, path in (("breast", SEG_MODEL_PATH), ("thyroid", SEG_MODEL_PATH),
                      ("kidney", "models/seg_kidney.pt")):
        if os.path.exists(path):
            m = SmallUNet(base=32)
            m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
            m.eval()
            seg_models[key] = m
    return organ_model, disease_models, seg_models


def segment(seg_model, processed):
    """Return (mask 0/1 uint8 256x256, lesion area %, bbox w x h in px)."""
    x = torch.from_numpy(processed).float().unsqueeze(0).unsqueeze(0) / 255.0
    with torch.no_grad():
        # test-time augmentation: average original + horizontal flip
        p1 = torch.sigmoid(seg_model(x))[0, 0].numpy()
        p2 = torch.sigmoid(seg_model(torch.flip(x, dims=[3])))[0, 0].numpy()[:, ::-1]
        prob = (p1 + p2) / 2.0
    mask = (prob > 0.35).astype(np.uint8)
    # keep only the largest connected component (removes speckles)
    _n, _lab, _stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if _n > 1:
        _big = 1 + int(np.argmax(_stats[1:, cv2.CC_STAT_AREA]))
        mask = (_lab == _big).astype(np.uint8)
    area_pct = float(mask.mean() * 100.0)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return mask, 0.0, (0, 0)
    bbox = (int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return mask, area_pct, bbox


def make_pdf(text):
    """Minimal one-page PDF from plain text, no extra library needed."""
    lines = []
    for raw in text.split("\n"):
        lines.extend(textwrap.wrap(raw, width=88) or [""])
    stream = ["BT /F1 11 Tf 50 800 Td 14 TL"]
    for i, line in enumerate(lines[:52]):
        esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.append(f"({esc}) Tj" + (" T*" if i < len(lines) - 1 else ""))
    stream.append("ET")
    content = "\n".join(stream).encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for off in offsets:
        pdf += f"{off:010d} 00000 n \n".encode()
    pdf += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF").encode()
    return bytes(pdf)


def main():
    st.set_page_config(page_title="HealthUniNet", layout="wide")
    st.title("HealthUniNet")
    st.caption(
        "Unified explainable multi-organ ultrasound diagnosis - "
        "research prototype, not a diagnostic device. Version: app v24"
    )

    uploaded = st.file_uploader(
        "Upload an ultrasound image or video (breast, thyroid, liver or kidney)",
        type=["png", "jpg", "jpeg", "mp4", "avi", "mov"],
    )
    if uploaded is None:
        st.info("Upload an image or video: the system detects the organ, then the disease.")
        return

    _is_video = uploaded.name.lower().endswith((".mp4", ".avi", ".mov"))
    if _is_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as _vt:
            _vt.write(uploaded.getbuffer())
            _vpath = _vt.name
        _cap = cv2.VideoCapture(_vpath)
        _total = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        _frames = []
        for _i in range(10):
            _cap.set(cv2.CAP_PROP_POS_FRAMES, int(_total * _i / 10))
            _ok, _fr = _cap.read()
            if _ok:
                _frames.append(_fr)
        _cap.release()
        if not _frames:
            st.error("Could not read frames from this video.")
            st.stop()
        # middle frame is analysed in detail; frame count shown to user
        st.info(f"Video: {len(_frames)} frames sampled, middle frame analysed below.")
        _mid = _frames[len(_frames) // 2]
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, _mid)
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

    organ_model, disease_models, seg_models = load_models()
    processed = preprocess(tmp_path)
    processed_std = processed.copy()  # segmentation was trained on this

    def to_tensor(img):
        x = torch.from_numpy(img).float() / 255.0
        return x.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        organ_probs = torch.softmax(organ_model(to_tensor(processed)), dim=1)[0]
    # Non-ultrasound check: colour saturation + dark background fraction
    _bgr = cv2.imread(tmp_path)
    _hsv = cv2.cvtColor(_bgr, cv2.COLOR_BGR2HSV)
    _sat = float(_hsv[:, :, 1].mean())
    _gray = cv2.cvtColor(_bgr, cv2.COLOR_BGR2GRAY)
    _dark = float((_gray < 30).mean())
    if _sat > 40 and _dark < 0.15:
        st.error("This image looks colourful - it may not be an ultrasound image. Please upload a grayscale ultrasound scan.")
        st.stop()
    organ = ORGANS[int(organ_probs.argmax())]
    organ_conf = float(organ_probs.max())
    override = st.selectbox(
        "Organ (auto-detected - doctor can change)",
        ["Auto: " + organ] + [o for o in ORGANS if o != organ],
    )
    if not override.startswith("Auto"):
        organ = override
        organ_conf = float(organ_probs[ORGANS.index(organ)])

    if organ not in DISEASES:
        st.info(f"Organ detected: {organ} (confidence {organ_conf:.2f}). Disease assessment for {organ} is not available yet - this organ is recognised but not yet assessed. Please consult a specialist.")
        st.write(f"{organ}: {organ_conf:.3f}")
        st.progress(float(organ_conf))
        st.stop()
    classes = DISEASES[organ][0]
    model = disease_models[organ]
    if organ in ("liver", "breast", "thyroid"):
        raw = cv2.imread(tmp_path, cv2.IMREAD_GRAYSCALE)
        processed = cv2.resize(raw, (256, 256))
    x = to_tensor(processed)
    x.requires_grad_(True)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = int(probs.argmax())
    finding = classes[pred]
    finding_conf = float(probs[pred])
    cam, _ = gradcam(model, x, pred)

    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base, 0.6, heatmap, 0.4, 0)

    # --- Segmentation mask + lesion size (breast / thyroid only) ---
    lesion_area_pct = None
    mask_overlay = None
    bbox = None
    if organ in SEG_ORGANS:
        seg_model = seg_models.get(organ)
        if seg_model is not None:
            seg_input = cv2.resize(cv2.imread(tmp_path, cv2.IMREAD_GRAYSCALE), (256, 256)) if organ == "kidney" else processed_std
            mask, lesion_area_pct, bbox = segment(seg_model, seg_input)
            mask_overlay = cv2.cvtColor(processed_std, cv2.COLOR_GRAY2RGB)
            mask_overlay[mask > 0] = (
                0.5 * mask_overlay[mask > 0] + np.array([127, 0, 0])
            ).astype(np.uint8)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(mask_overlay, contours, -1, (255, 0, 0), 2)
        else:
            st.warning(
                "Segmentation model not found (models/seg_unet.pt) - "
                "showing classification and report without lesion size."
            )

    cols = st.columns(4 if mask_overlay is not None else 3)
    with cols[0]:
        st.image(uploaded, caption="Uploaded image", width="stretch")
    with cols[1]:
        st.image(processed, caption="Processed", width="stretch")
    with cols[2]:
        st.image(overlay, caption="Grad-CAM heatmap", width="stretch")
    if mask_overlay is not None:
        with cols[3]:
            st.image(mask_overlay, caption=("Kidney segmentation" if organ == "kidney" else "Lesion segmentation"), width="stretch")

    st.subheader(
        f"Organ: {organ} (confidence {organ_conf:.2f}) | "
        f"Finding: {finding} (confidence {finding_conf:.2f})"
    )
    if lesion_area_pct is not None and finding != "normal":
        st.write(
            f"{'Kidney region size' if organ == 'kidney' else 'Lesion size'} (segmentation estimate): "
            f"{lesion_area_pct:.1f}% of image area, "
            f"bounding box {bbox[0]} x {bbox[1]} px (256 x 256 image)."
        )

    st.write(f"{organ}: {organ_conf:.3f}")
    st.progress(float(organ_conf))
    st.write(f"{organ} disease probabilities:")
    for name, p in zip(classes, probs.tolist()):
        st.write(f"{name}: {p:.3f}")
        st.progress(float(p))

    if finding_conf < CONFIDENCE_THRESHOLD or organ_conf < CONFIDENCE_THRESHOLD:
        st.warning("Low confidence - flag for manual review by a clinician.")
    else:
        st.success("Confidence above threshold.")

    # --- Structured report + closed-loop verification ---
    report = generate_report(
        organ, finding, organ_conf, finding_conf,
        lesion_area_pct=lesion_area_pct,
    )
    if organ == "gallbladder":
        st.warning("Caution: the gallbladder model was trained only on disease "
                   "images and cannot confirm a normal gallbladder. A normal "
                   "gallbladder can look like a disease pattern here - "
                   "specialist confirmation is required.")
    _lv = learned_verify(report["text"]) if organ != "gallbladder" else None
    if organ == "gallbladder":
        st.write("Learned Bi-GRU verifier: not yet trained for gallbladder reports.")
    if _lv is not None:
        st.write(f"Learned Bi-GRU verifier reads report as: organ={_lv[0]}, finding={_lv[1]}")
    ok, problems = verify_report(
        report, organ, finding, organ_conf, finding_conf
    )
    st.subheader("Structured report")
    st.text(report["text"])
    st.subheader("বাংলা রিপোর্ট")
    st.text(render_text_bn(report))
    if ok:
        st.success("Report verification: PASSED - report matches image findings.")
    else:
        st.warning(
            "Report verification: FLAGGED FOR MANUAL REVIEW - "
            + "; ".join(problems)
        )
    st.download_button(
        "Download report (PDF)",
        data=make_pdf(report["text"]),
        file_name=f"healthuninet_{organ}_{finding}_report.pdf",
        mime="application/pdf",
    )

    st.caption(
        "AI-assisted result for research only. Final diagnostic "
        "responsibility remains with the treating physician."
    )
    os.unlink(tmp_path)


if __name__ == "__main__":
    main()
