"""Step 4: detect + classify objects in a video, assign a threat level to each one,
and save an annotated video. You give the input video only once.

Usage:
    python infer_video.py input.mp4 output.mp4              (detection + threat levels)
    python infer_video.py input.mp4 output.mp4 --no-threat  (plain detection boxes only)"""
import sys, cv2
from ultralytics import YOLO

WEIGHTS = "runs/aerial/weights/best.pt"
IMGSZ, CONF = 416, 0.25


def run(src, dst, threat=True):
    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))        # 3 -> width, 4 -> height
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    assessor = None
    if threat:
        from threat_assessment import ThreatAssessor
        assessor = ThreatAssessor(model.names)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # detection + classification (tracking gives each object a stable ID across frames)
        res = model.track(frame, persist=True, imgsz=IMGSZ, conf=CONF, device="cpu",
                          verbose=False, tracker="bytetrack.yaml")[0]
        if assessor:
            frame = assessor.update(frame, res, idx)       # threat level + drawing
        else:
            frame = res.plot()                              # plain boxes
        out.write(frame)
        idx += 1

    cap.release(); out.release()
    print(f"saved {dst}  ({idx} frames)")
    if assessor:
        assessor.finish()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit("Usage: python infer_video.py input.mp4 output.mp4 [--no-threat]")
    run(args[0], args[1], threat="--no-threat" not in sys.argv)