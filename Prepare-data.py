"""Step 1: videos -> frames, crops, YOLO dataset. Splits are done PER VIDEO so
frames of one video never appear in both train and test (no leakage)."""
import csv, random, shutil
from collections import defaultdict
import cv2
import numpy as np
from Config import *


def parse_name(path):
    # IR_HELICOPTER_054 -> ("IR", "helicopter", "054")
    p = path.stem.split("_")
    return p[0], p[1].lower(), p[2] if len(p) > 2 else "0"


def boxes_from_csv(video_path):
    hits = list(LABELS_CSV_DIR.rglob(f"{video_path.stem}.csv"))
    if not hits:
        return None
    f = hits[0]
    out = defaultdict(list)
    with open(f) as fh:
        for r in csv.DictReader(fh):
            out[int(r["frame"])].append(tuple(float(r[k]) for k in "xywh"))
    return out


def boxes_from_mat(video_path):
    hits = list(DATA_DIR.rglob(f"{video_path.stem}_LABELS.mat"))
    if not hits:
        return None
    mat = hits[0]
    try:
        from scipy.io import loadmat
        m = loadmat(str(mat), squeeze_me=True, struct_as_record=False)
    except Exception:
        return None
    for k, v in m.items():
        if k.startswith("__") or not (isinstance(v, np.ndarray) and v.dtype == object):
            continue
        items = list(v.ravel())
        ok = len(items) > 5 and all(
            isinstance(e, np.ndarray) and e.dtype != object and (e.size == 0 or e.shape[-1] == 4)
            for e in items)
        if ok:
            return {i: [tuple(b) for b in np.atleast_2d(e)] for i, e in enumerate(items) if e.size}
    return None


def main():
    random.seed(SEED)
    videos = sorted(DATA_DIR.rglob("*.mp4"))   # searches Video_IR / Video_V subfolders too
    by_class = defaultdict(list)
    for v in videos:
        sensor, cls, _ = parse_name(v)
        if cls in CLASSES:
            by_class[cls].append(v)
        else:
            print("skipping (unknown class):", v.name)

    split_of = {}
    for cls, vs in by_class.items():
        random.shuffle(vs)
        n = len(vs)
        n_val, n_test = max(1, round(.15 * n)), max(1, round(.15 * n))
        for i, v in enumerate(vs):
            split_of[v] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        print(f"{cls}: {n} videos")

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR) # deletes everything in the directory
    n_labeled = 0
    # Processing each video
    for v, split in split_of.items():
        _, cls, _ = parse_name(v)
        cid = CLASSES.index(cls) # assiging class id [0,1,2,3]
        boxes = boxes_from_csv(v) or boxes_from_mat(v)
        n_labeled += boxes is not None
        # Extracting the frames from the video
        cap = cv2.VideoCapture(str(v))
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % FRAME_STRIDE == 0:
                H, W = frame.shape[:2]
                name = f"{v.stem}_{idx:05d}"
                fb = boxes.get(idx, []) if boxes else []

                # ---- classification images: crops if boxes exist, else whole frame
                d = CLS_DIR / split / cls
                d.mkdir(parents=True, exist_ok=True)
                if fb:
                    for j, (x, y, w, h) in enumerate(fb):
                        px, py = 0.5 * w, 0.5 * h            # 50% context padding
                        x0, y0 = int(max(0, x - px)), int(max(0, y - py))
                        x1, y1 = int(min(W, x + w + px)), int(min(H, y + h + py))
                        if x1 - x0 > 4 and y1 - y0 > 4:
                            cv2.imwrite(str(d / f"{name}_{j}.jpg"), frame[y0:y1, x0:x1]) # save the cropped image
                elif not boxes:
                    cv2.imwrite(str(d / f"{name}.jpg"), frame)

                # ---- detection dataset (only for frames that have boxes)
                if fb:
                    (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
                    (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(YOLO_DIR / "images" / split / f"{name}.jpg"), frame)
                    with open(YOLO_DIR / "labels" / split / f"{name}.txt", "w") as f:
                        for x, y, w, h in fb:
                            x, y = max(0, x), max(0, y)
                            w, h = min(w, W - x), min(h, H - y)
                            f.write(f"{cid} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                                    f"{w / W:.6f} {h / H:.6f}\n")
            idx += 1
        cap.release()

    (WORK_DIR).mkdir(exist_ok=True)
    with open(WORK_DIR / "dataset.yaml", "w") as f:
        f.write(f"path: {YOLO_DIR.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(f"\nDone. {n_labeled}/{len(split_of)} videos had box labels.")
    if n_labeled == 0:
        print("No labels could be read -> classifier uses full frames; detector can't be trained yet.\n"
              "Run matlab_export_labels.m to create CSVs next to the videos, then re-run this script.")


if __name__ == "__main__":
    main()