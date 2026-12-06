"""Compare the trained YOLOv8 detector on IR vs Visible test frames.
Run after train_detector.py:   python evaluate_ir_vs_visible.py
Outputs: sensor_eval/sensor_comparison.csv and sensor_eval/sensor_comparison.png"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg") # use to save img in the background
import matplotlib.pyplot as plt
from ultralytics import YOLO

WEIGHTS = "runs/aerial/weights/best.pt"
YOLO_DIR = Path("prepared/yolo")
SPLIT = "test"
IMGSZ = 416
CLASSES = ["airplane", "bird", "drone", "helicopter"]

OUT = Path("sensor_eval")
OUT.mkdir(exist_ok=True)
img_dir = YOLO_DIR / "images" / SPLIT

groups = {"IR": [], "V": []}
for p in sorted(img_dir.glob("*.jpg")):
    sensor = p.name.split("_")[0]
    if sensor in groups:
        groups[sensor].append(p.resolve().as_posix())

model = YOLO(WEIGHTS)
names_yaml = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
results = {}

for sensor, files in groups.items():
    if not files:
        print(f"{sensor}: no {SPLIT} images found, skipping")
        continue
    lst = OUT / f"{sensor}_{SPLIT}.txt"
    lst.write_text("\n".join(files))
    yaml = OUT / f"{sensor}.yaml"
    yaml.write_text(f"path: {OUT.resolve().as_posix()}\ntrain: {lst.name}\nval: {lst.name}\nnames:\n{names_yaml}")
    m = model.val(data=str(yaml), imgsz=IMGSZ, device="cpu", split="val", plots=False,
                  project=str(OUT / "runs"), name=sensor, exist_ok=True, verbose=False)
    per_class = {}
    for k, ci in enumerate(m.box.ap_class_index):
        per_class[CLASSES[int(ci)]] = dict(
            P=m.box.p[k], R=m.box.r[k], mAP50=m.box.ap50[k], mAP=m.box.ap[k])
    results[sensor] = dict(
        images=len(files), P=m.box.mp,
        R=m.box.mr, mAP50=m.box.map50,
        mAP=m.box.map, per_class=per_class)

rows = []
print(f"\n{'Sensor':<8}{'Class':<12}{'P':>7}{'R':>7}{'mAP50':>8}{'mAP50-95':>10}")
for sensor, r in results.items():
    print(f"{sensor:<8}{'ALL':<12}{r['P']:>7.3f}{r['R']:>7.3f}{r['mAP50']:>8.3f}{r['mAP']:>10.3f}   ({r['images']} images)")
    rows.append([sensor, "ALL", r["images"], r["P"], r["R"], r["mAP50"], r["mAP"]])
    for c, v in r["per_class"].items():
        print(f"{'':<8}{c:<12}{v['P']:>7.3f}{v['R']:>7.3f}{v['mAP50']:>8.3f}{v['mAP']:>10.3f}")
        rows.append([sensor, c, "", v["P"], v["R"], v["mAP50"], v["mAP"]])
with open(OUT / "sensor_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sensor", "class", "images", "precision", "recall", "mAP50", "mAP50-95"])
    w.writerows(rows)

# ---- chart: mAP50 per class, IR vs Visible
labels = ["ALL"] + CLASSES
fig, ax = plt.subplots(figsize=(8, 4))
width = 0.38
for i, (sensor, r) in enumerate(results.items()):
    vals = [r["mAP50"]] + [r["per_class"].get(c, {}).get("mAP50", 0) for c in CLASSES]
    ax.bar([x + i * width for x in range(len(labels))], vals, width, label=sensor)
ax.set_xticks([x + width / 2 for x in range(len(labels))])
ax.set_xticklabels(labels)
ax.set_ylabel("mAP50")
ax.set_title("YOLOv8: IR vs Visible (test videos)")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "sensor_comparison.png", dpi=150)
print("\nSaved sensor_eval/sensor_comparison.csv and .png")