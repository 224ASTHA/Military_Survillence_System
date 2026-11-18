"""Step 3: detector. YOLOv8n fine-tuned on your boxes; it also outputs the class
(airplane/bird/drone/helicopter), so it does detection + classification in one model."""
from ultralytics import YOLO
from Config import *

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(WORK_DIR / "dataset.yaml"),
        epochs=30, imgsz=416, batch=8 device="cpu", workers=2,
        patience=8 , seed=SEED, project="runs", name="aerial",
        mosaic=1.0, fliplr=0.5, flipud=0.0,
    )
    metrics = model.val(split="test", device="cpu")
    print("test mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)