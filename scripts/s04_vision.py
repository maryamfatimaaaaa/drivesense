"""Stage 2 runner / check.

    python -m scripts.s04_vision --check                 # smoke test on sample images + a generated clip
    python -m scripts.s04_vision --videos <dir>          # real data: count every <trip_id>.mp4, write cache
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from drivesense import config as C, vision as V

ASSETS = C.ROOT / "assets"


def make_clip(img_path, out_path, seconds=12, fps=10):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(seconds * fps):
        dx = int(20 * np.sin(i / fps))                 # gentle pan so frames differ
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        vw.write(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    vw.release()


def check():
    out = {}
    for name in ["bus.jpg", "zidane.jpg"]:
        img = cv2.imread(str(ASSETS / name))
        V.count_frame(img)                               # warm-up
        t = time.time()
        counts, boxes = V.count_frame(img)
        out[name] = dict(counts=counts, n_boxes=len(boxes), latency_ms=round(1000 * (time.time() - t), 1))
        cv2.imwrite(str(C.RESULTS_DIR / "figures" / f"yolo_{name}"), V.annotate(img, boxes))
    clip = ASSETS / "demo_clip.mp4"
    make_clip(ASSETS / "bus.jpg", clip)
    t = time.time()
    df = V.count_video(clip, trip_id="demo")
    out["demo_clip"] = dict(frames_sampled=len(df), seconds=round(time.time() - t, 2),
                            mean_counts=df.drop(columns=["trip_id", "frame_s"]).mean().round(2).to_dict())
    json.dump(out, open(C.RESULTS_DIR / "vision_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def run_dir(vdir):
    frames = []
    for p in sorted(Path(vdir).glob("*.mp4")):
        print("counting", p.name, flush=True)
        frames.append(V.count_video(p, trip_id=p.stem, cache=C.CACHE_DIR / "yolo" / f"{p.stem}.parquet"))
    pd.concat(frames).to_parquet(C.CACHE_DIR / "traffic_counts_real.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--videos")
    a = ap.parse_args()
    (C.RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    check() if a.check or not a.videos else run_dir(a.videos)
