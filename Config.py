from pathlib import Path

# ---- EDIT THESE ----------------------------------------------------------
DATA_DIR = Path(r"D:\Drone-Detection-dataset\DATA_DIR")      # folder with the .mp4 and *_LABELS.mat files
LABELS_CSV_DIR = Path(r"D:\Drone-Detection-dataset\LABELS_CSV_DIR")                  # where the exported <video>.csv label files live
WORK_DIR = Path("./prepared")              # frames / crops / yolo dataset go here
FRAME_STRIDE = 5                           # keep every 5th frame (frames are near-duplicates)
SEED = 42
# --------------------------------------------------------------------------

CLASSES = ["airplane", "bird", "drone", "helicopter"]
CLS_DIR = WORK_DIR / "cls"      # classification images (ImageFolder layout)
YOLO_DIR = WORK_DIR / "yolo"    # detection dataset (YOLO layout)