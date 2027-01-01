# audit_samorita_anomaly v2 - only anomaly/organ folders, skip Patient_Wise
import os
base = "data/samorita/dataset publish"
print("audit_samorita_anomaly v2")
for name in sorted(os.listdir(base)):
    if name == "Patient_Wise":
        continue
    top = os.path.join(base, name)
    if not os.path.isdir(top):
        continue
    for root, dirs, files in os.walk(top):
        imgs = [f for f in files if f.lower().endswith((".jpg",".jpeg",".png"))]
        if imgs:
            print(os.path.relpath(root, base), len(imgs))
