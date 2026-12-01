import sys
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import time

# ---------------- FORCE CPU ONLY ----------------
torch.cuda.is_available = lambda: False
print("Running on CPU only")

# ---------------- LOAD MODEL ----------------
model = YOLO("yolo11n.pt")

# ---------------- VIDEO PATH ----------------
video_path = sys.argv[1] if len(sys.argv) > 1 else "TTside.mp4"  # any road video
cap = cv2.VideoCapture(video_path)

# ---------------- FRAME SIZE ----------------
WIDTH, HEIGHT = 960, 540

# ---------------- ROI DRAWING ----------------
roi_points = []
drawing_done = False

def mouse_callback(event, x, y, flags, param):
    global roi_points, drawing_done
    if event == cv2.EVENT_LBUTTONDOWN and not drawing_done:
        roi_points.append((x, y))
        print(f"Point added: {(x, y)}")

# ---------------- HOLD LOGIC ----------------
HOLD_TIME = 4
last_seen_time = 0

# ---------------- FIRST FRAME (DRAW ROI) ----------------
ret, frame = cap.read()
frame = cv2.resize(frame, (WIDTH, HEIGHT))

cv2.namedWindow("Draw ROI - Click Points")
cv2.setMouseCallback("Draw ROI - Click Points", mouse_callback)

print("\nINSTRUCTIONS:")
print("• Click points around the road region")
print("• Click in CLOCKWISE order")
print("• Press 'ENTER' when done")

while True:
    temp = frame.copy()

    if len(roi_points) > 1:
        cv2.polylines(temp, [np.array(roi_points)], False, (255, 0, 0), 2)

    for p in roi_points:
        cv2.circle(temp, p, 4, (0, 0, 255), -1)

    cv2.imshow("Draw ROI - Click Points", temp)

    key = cv2.waitKey(1)
    if key == 13 and len(roi_points) >= 3:  # ENTER
        drawing_done = True
        break

cv2.destroyWindow("Draw ROI - Click Points")

roi_points = np.array(roi_points, dtype=np.int32)

# ---------------- MAIN LOOP ----------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    # ---------- DRAW VERY LIGHT ROI (20%) ----------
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

    # ---------- HOLD TIMER ----------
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

    cv2.imshow("Vehicle Detection - ROI Hold (CPU)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
