"""Phone-photo simulation test for organ model.
Version: phone_sim_test v1
Takes clean test caches, applies phone-photo effects (perspective warp,
brightness gradient/glare, blur, noise, JPEG compression, colour tint),
and measures organ accuracy drop. No training - measurement only.
"""
import os, sys, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, torch
from train_transfer import TransferModel

print("phone_sim_test v1")
ORGANS = ["breast", "thyroid", "liver", "kidney",
          "gallbladder", "spleen", "pancreas", "ovary"]
X = np.load("data/cache_organ8c_test.npy")
y = np.load("data/cache_organ8c_test_y.npy")
print("test", X.shape, np.bincount(y, minlength=8))
model = TransferModel(num_classes=8)
model.load_state_dict(torch.load("models/organ8_mobilenet.pt",
                                 map_location="cpu"), strict=False)
model.eval()


def predict(imgs):
    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            x = torch.from_numpy(imgs[i:i+32]).float().unsqueeze(1) / 255.0
            preds += model(x).argmax(1).tolist()
    return np.array(preds)


def phone_effect(img, rng):
    h, w = img.shape
    # perspective warp (photo taken at an angle)
    m = 18
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-m, m, src.shape).astype(np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst),
                              (w, h), borderValue=0)
    # brightness gradient + glare spot
    gx = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(1.0, 1.25), w)
    out = np.clip(out.astype(np.float32) * gx[None, :], 0, 255)
    cy, cx = rng.integers(0, h), rng.integers(0, w)
    yy, xx = np.mgrid[0:h, 0:w]
    glare = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 60 ** 2)))
    out = np.clip(out + glare * rng.uniform(20, 60), 0, 255)
    # gamma + contrast
    out = 255.0 * (out / 255.0) ** rng.uniform(0.8, 1.25)
    # blur (out of focus / motion)
    k = int(rng.choice([3, 5]))
    out = cv2.GaussianBlur(out.astype(np.uint8), (k, k), 0)
    # sensor noise
    out = np.clip(out.astype(np.float32)
                  + rng.normal(0, 6, out.shape), 0, 255).astype(np.uint8)
    # JPEG compression artefacts
    ok, enc = cv2.imencode(".jpg", out,
                           [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 75))])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return out


clean = predict(X)
print(f"CLEAN organ acc {(clean == y).mean():.3f}")
for name in range(8):
    m = y == name
    if m.sum():
        print(f"  {ORGANS[name]}: {(clean[m] == y[m]).mean():.3f} ({m.sum()})")

rng = np.random.default_rng(42)
Xp = np.stack([phone_effect(im, rng) for im in X])
np.save("data/cache_organ8c_test_phone.npy", Xp)
pred = predict(Xp)
print(f"PHONE-SIM organ acc {(pred == y).mean():.3f}")
for name in range(8):
    m = y == name
    if m.sum():
        print(f"  {ORGANS[name]}: {(pred[m] == y[m]).mean():.3f} ({m.sum()})")
print("done")
