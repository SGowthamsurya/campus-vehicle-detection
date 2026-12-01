# Campus Vehicle Detection — ROI occupancy with YOLO

**Real-time detection of vehicles inside a user-drawn road zone, turned into a stable "zone occupied" signal — built for two approaches of a campus junction at VIT Vellore and running on a plain CPU.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![YOLO](https://img.shields.io/badge/detector-YOLO11n-00FFFF) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8) ![CPU](https://img.shields.io/badge/runs%20on-CPU-lightgrey)

---

## How it works

```mermaid
flowchart LR
    V[Road camera / video] --> F[Resize 960x540]
    F --> Y[YOLO11n detection<br/>bicycle · car · motorcycle · bus · truck]
    Y --> C[Box centre]
    C --> P{Inside ROI polygon?<br/>cv2.pointPolygonTest}
    P -- yes --> T[Refresh last-seen time]
    T --> H[Hold timer 4 s<br/>removes flicker]
    P -- no --> H
    H --> O[Occupied = 1 / 0<br/>overlay + count]
```

1. **Draw the zone:** on the first frame, click the corners of the road region (clockwise) and press **Enter**.
2. **Detect:** every frame runs YOLO11n; only vehicle classes (COCO 1, 2, 3, 5, 7) are kept.
3. **Decide:** a vehicle counts only if its box centre lies inside the polygon (`pointPolygonTest`).
4. **Stabilise:** a 4-second hold keeps the zone "occupied" across missed detections, so the output does not flicker — the signal you would feed to a warning light or a controller.

The ROI is drawn on screen, so the same script works for any camera angle — it was used on two approaches of a campus junction.

## Run

```bash
pip install -r requirements.txt          # YOLO11n weights download automatically on first run
python roi_vehicle_detector.py my_road_video.mp4          # live view
python roi_vehicle_detector_record.py my_road_video.mp4   # also saves output/yolo2_output.mp4
```

Press **q** to quit.

## Files

| File | Purpose |
|---|---|
| `roi_vehicle_detector.py` | Live ROI occupancy view |
| `roi_vehicle_detector_record.py` | Same pipeline, writes the annotated video |

Demo videos are not included: they show identifiable people on campus.

## Skills shown

Object detection with Ultralytics YOLO · geometric filtering with polygons · temporal smoothing with a hold timer · interactive OpenCV tools · CPU-only real-time inference.

---
*Gowthamsurya S · B.Tech ECE, VIT Vellore · [LinkedIn](https://linkedin.com/in/gowthamsuryasconnect)*
