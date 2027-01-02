"""Make a test ultrasound video from a folder of images.

Usage:
    python src\\make_test_video.py <image_folder> [output.mp4]

Each image becomes ~1 second of video (10 fps), so the app's
10-frame sampling picks frames from different images and the
multi-frame averaging can be verified.
"""
import os
import sys

import cv2

folder = sys.argv[1] if len(sys.argv) > 1 else "."
out_path = sys.argv[2] if len(sys.argv) > 2 else "test_ultrasound.mp4"

files = sorted(
    f for f in os.listdir(folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
)
if not files:
    print(f"No images found in {folder}")
    sys.exit(1)

first = cv2.imread(os.path.join(folder, files[0]))
h, w = first.shape[:2]
writer = cv2.VideoWriter(
    out_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h)
)
for name in files:
    img = cv2.imread(os.path.join(folder, name))
    if img is None:
        continue
    img = cv2.resize(img, (w, h))
    for _ in range(10):  # 1 second per image at 10 fps
        writer.write(img)
writer.release()
print(f"Wrote {out_path} from {len(files)} images ({w}x{h})")
