"""Step 4: run the trained detector on a video and save an annotated copy.
Usage: python infer_video.py input.mp4 output.mp4"""
import sys, cv2
from ultralytics import YOLO

WEIGHTS = "runs/aerial/weights/best.pt"
src, dst = sys.argv[1], sys.argv[2]
model = YOLO(WEIGHTS)
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
W, H = int(cap.get(3)), int(cap.get(4)) # 3 -> retrieves width , 4 -> retrieves height
out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.predict(frame, imgsz=416, conf=0.25, device="cpu", verbose=False)[0]
    out.write(res.plot())
cap.release(); out.release()
print("saved", dst)