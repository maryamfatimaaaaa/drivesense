"""Stage 2 - road-facing video -> per-frame traffic counts with pretrained YOLOv8n.

Inference only (COCO weights, no training). Video is sampled at 1 frame/s; per-frame
counts of person/bicycle/car/motorcycle/bus/truck are cached to parquet so the
expensive step runs once per trip.

Known limitation: COCO has no 'rickshaw' / 'qingqi' class; these are usually
detected as motorcycle or car (documented in docs/03_models.md).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C

_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        _MODEL = YOLO(str(C.YOLO_WEIGHTS))
    return _MODEL


def count_frame(img_bgr: np.ndarray) -> tuple[dict, list]:
    res = get_model().predict(img_bgr, imgsz=C.YOLO_IMGSZ, conf=C.YOLO_CONF, iou=C.YOLO_IOU,
                              classes=list(C.COCO_TRAFFIC), verbose=False)[0]
    counts = {name: 0 for name in C.COCO_TRAFFIC.values()}
    boxes = []
    for cls, conf, xyxy in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
        name = C.COCO_TRAFFIC[int(cls)]
        counts[name] += 1
        boxes.append((name, round(conf, 2), [round(v) for v in xyxy]))
    return counts, boxes


def sample_frames(video_path: str | Path, fps: float = C.FRAME_SAMPLE_FPS, max_s: float | None = None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {video_path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native / fps)))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = i / native
            if max_s is not None and t >= max_s:
                break
            yield t, frame
        i += 1
    cap.release()


def count_video(video_path, trip_id="upload", cache: Path | None = None, max_s=None) -> pd.DataFrame:
    if cache is not None and Path(cache).exists():
        return pd.read_parquet(cache)
    rows = []
    for t, frame in sample_frames(video_path, max_s=max_s):
        c, _ = count_frame(frame)
        rows.append(dict(trip_id=trip_id, frame_s=int(round(t)), **c))
    df = pd.DataFrame(rows)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df


def annotate(img_bgr, boxes):
    out = img_bgr.copy()
    colors = {"car": (255, 140, 0), "motorcycle": (0, 200, 255), "truck": (0, 0, 255), "bus": (180, 0, 180),
              "person": (0, 200, 0), "bicycle": (200, 200, 0)}
    for name, conf, (x1, y1, x2, y2) in boxes:
        col = colors.get(name, (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{name} {conf:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return out
