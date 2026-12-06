"""Threat-level scoring for YOLOv8 detections.
Used by infer_video.py (one command does detection + classification + threat levels).
It can also be run on its own:  python threat_assessment.py input.mp4 output.mp4

Each tracked object gets LOW / MEDIUM / HIGH from three things:
  1. object category (drone > helicopter > airplane > bird)
  2. detection confidence (average over the recent frames)
  3. detection frequency (fraction of the last WINDOW frames the object was seen)
The risk numbers below are placeholders. Tune them for your own site and rules."""
import sys, csv
from collections import deque
import cv2

# ---- EDIT THESE -----------------------------------------------------------
WINDOW = 30
CLASS_RISK = {"drone": 1.0, "helicopter": 0.7, "airplane": 0.45, "bird": 0.1}
W_CLASS, W_CONF, W_FREQ = 0.5, 0.2, 0.3
HIGH_T, MEDIUM_T = 0.70, 0.45
CLASS_MAX_LEVEL = {"bird": "LOW"}
LOG_FILE = "threat_log.csv"
# ---------------------------------------------------------------------------

LEVELS = ["LOW", "MEDIUM", "HIGH"]
COLORS = {
    "LOW": (0, 180, 0),
    "MEDIUM": (0, 165, 255),
    "HIGH": (0, 0, 255)
}

# Threat score
def level_from_score(score, cls):
    lvl = "HIGH" if score >= HIGH_T else "MEDIUM" if score >= MEDIUM_T else "LOW"
    cap = CLASS_MAX_LEVEL.get(cls)
    if cap and LEVELS.index(lvl) > LEVELS.index(cap):
        lvl = cap
    return lvl


class ThreatAssessor:
    def __init__(self, names, log_file=LOG_FILE):
        self.names = names
        self.state = {}
        self.log = open(log_file, "w", newline="")
        self.wr = csv.writer(self.log) # write csv writer object into the file
        self.wr.writerow([
            "frame", "track_id", "class",
            "confidence", "frequency", "score", "level"
        ])

    def update(self, frame, res, idx):
        counts = {l: 0 for l in LEVELS}
        for i, b in enumerate(res.boxes):
            cls = self.names[int(b.cls)]
            conf = float(b.conf)
            tid = int(b.id) if b.id is not None else -(i + 1)   # no id -> treated as a one-off
            s = self.state.setdefault(
                tid,
                dict(hits=deque(),
                     confs=deque(maxlen=WINDOW),
                     cls=cls, best=0.0, level="LOW", seen=0))
            s["hits"].append(idx)
            while s["hits"] and s["hits"][0] <= idx - WINDOW:
                s["hits"].popleft()
            s["confs"].append(conf)
            s["seen"] += 1
            freq = len(s["hits"]) / WINDOW
            avg_conf = sum(s["confs"]) / len(s["confs"])
            score = W_CLASS * CLASS_RISK.get(cls, 0.5) + W_CONF * avg_conf + W_FREQ * freq
            lvl = level_from_score(score, cls)
            if score > s["best"]:
                s["best"], s["level"] = score, lvl
            counts[lvl] += 1

            x1, y1, x2, y2 = map(int, b.xyxy[0])
            color = COLORS[lvl]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"{cls} {lvl} {conf:.2f}" + (f" #{tid}" if tid >= 0 else "")
            cv2.putText(frame, tag, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            self.wr.writerow([idx, tid, cls, f"{conf:.3f}", f"{freq:.2f}", f"{score:.3f}", lvl])

        cv2.putText(frame, f"HIGH {counts['HIGH']}  MEDIUM {counts['MEDIUM']}  LOW {counts['LOW']}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame

    def finish(self):
        self.log.close()
        print(f"threat log saved to {LOG_FILE}")
        print("\nObjects seen (highest level reached):")
        if not self.state:
            print("  none")
        for tid, s in sorted(self.state.items(), key=lambda kv: -kv[1]["best"]):
            print(f"  #{tid:<4} {s['cls']:<11} {s['level']:<7} score {s['best']:.2f}  frames seen {s['seen']}")


if __name__ == "__main__":
    import infer_video
    infer_video.run(sys.argv[1], sys.argv[2], threat=True)