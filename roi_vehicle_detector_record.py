import sys
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import time
import os

# ---------------- FORCE CPU ONLY ----------------
torch.cuda.is_available = lambda: False
print("Running on CPU only")

# ---------------- LOAD MODEL ----------------
model = YOLO("yolo11n.pt")

# ---------------- PATHS ----------------
video_path = sys.argv[1] if len(sys.argv) > 1 else "Jblockside.mp4"  # any road video
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "yolo2_output.mp4")

cap = cv2.VideoCapture(video_path)

# ---------------- VIDEO PROPS ----------------
WIDTH, HEIGHT = 960, 540
fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (WIDTH, HEIGHT))

# ---------------- FIXED ROI ----------------
roi_points = np.array([
    (522, 239),
    (619, 240),
    (828, 374),
    (400, 388),
    (445, 368),
    (473, 346),
    (499, 330),
    (518, 311),
    (523, 294),
    (526, 263)
], dtype=np.int32)

# ---------------- COUNT HOLD ----------------
HOLD_TIME = 4
last_seen_time = 0

# ---------------- MAIN LOOP ----------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # ROI overlay (20%)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [roi_points], (255, 0, 0))
    frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)
    cv2.polylines(frame, [roi_points], True, (255, 0, 0), 2)

    roi_occupied = False
    current_time = time.time()

    results = model(frame, device="cpu", verbose=False)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])

            if cls_id in [1, 2, 3, 5, 7]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if cv2.pointPolygonTest(roi_points, (cx, cy), False) >= 0:
                    roi_occupied = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)

                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    if roi_occupied:
        last_seen_time = current_time

    display_count = 1 if (current_time - last_seen_time <= HOLD_TIME) else 0

    cv2.putText(
        frame,
        f"Count: {display_count}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 255),
        4
    )

    # -------- SAVE FRAME --------
    out.write(frame)

    cv2.imshow("Vehicle Detection - Fixed ROI (CPU)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------- CLEANUP ----------------
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Saved output video to:\n{output_path}")
