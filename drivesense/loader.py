"""Adapter from the real V-SenseDrive PK release to DriveSense's harmonised schema.

The public release (Google Drive, see arXiv:2509.18187) contains Phyphox exports
(Excel workbook, one sheet per modality) plus processed CSVs and road-facing
video. Column names below follow the Phyphox export convention; CHECK THEM
against the files you download and edit COLUMN_MAP if they differ.

Expected layout (edit TRIP_GLOB if yours differs):
    <root>/processed/<trip_id>.csv     merged sensor table per trip
    <root>/metadata.csv                trip_id, driver_id, road_type, session_label
    <root>/video/<trip_id>.mp4         road-facing video (optional)

Harmonised output columns: trip_id, driver_id, road_type, session_label, time_s,
speed_kmh, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z, pitch, lat, lon
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

COLUMN_MAP = {
    "Time (s)": "time_s",
    "Linear Acceleration x (m/s^2)": "accel_x",
    "Linear Acceleration y (m/s^2)": "accel_y",
    "Linear Acceleration z (m/s^2)": "accel_z",
    "Gyroscope x (rad/s)": "gyro_x",
    "Gyroscope y (rad/s)": "gyro_y",
    "Gyroscope z (rad/s)": "gyro_z",
    "Latitude (°)": "lat",
    "Longitude (°)": "lon",
    "Velocity (m/s)": "speed_ms",
    # processed-layer names used in the paper's rule table
    "Speed": "speed_kmh", "Accel_X": "accel_x", "Gyro_Y": "gyro_y", "Gyro_Z": "gyro_z", "Pitch": "pitch",
}
TRIP_GLOB = "processed/*.csv"


def _harmonise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    if "speed_kmh" not in df and "speed_ms" in df:
        df["speed_kmh"] = df["speed_ms"] * 3.6
    if "speed_kmh" not in df and {"lat", "lon"} <= set(df.columns):
        # paper: speed = geodesic distance / dt * 3.6 (1 Hz GPS)
        lat, lon = np.radians(df["lat"].ffill()), np.radians(df["lon"].ffill())
        d = 6371000 * np.sqrt((lat.diff()) ** 2 + (np.cos(lat) * lon.diff()) ** 2)
        df["speed_kmh"] = (d / df["time_s"].diff()).fillna(0).rolling(10, min_periods=1).mean() * 3.6
    if "pitch" not in df:
        # small-angle pitch estimate from the gravity-free accel is not possible; integrate gyro_x instead
        df["pitch"] = (df.get("gyro_x", 0) * df["time_s"].diff().fillna(0)).cumsum()
        df["pitch"] -= df["pitch"].rolling(int(30 * C.SENSOR_HZ), min_periods=1).mean()  # remove drift
    # resample to the harmonised 10 Hz grid
    df = df.sort_values("time_s").drop_duplicates("time_s")
    t = np.arange(df.time_s.min(), df.time_s.max(), 1 / C.SENSOR_HZ)
    out = pd.DataFrame({"time_s": t})
    for col in ["speed_kmh", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "pitch"]:
        out[col] = np.interp(t, df.time_s, df[col].interpolate().bfill().ffill()) if col in df else 0.0
    for col in ["lat", "lon"]:
        g = df[["time_s", col]].dropna() if col in df else pd.DataFrame()
        out[col] = np.nan
        if len(g):
            idx = np.searchsorted(t, g.time_s.to_numpy()).clip(0, len(t) - 1)
            out.loc[idx, col] = g[col].to_numpy()
    return out


def load_real(root: str | Path):
    root = Path(root)
    meta = pd.read_csv(root / "metadata.csv")
    frames = []
    for p in sorted(root.glob(TRIP_GLOB)):
        tid = p.stem
        m = meta[meta.trip_id.astype(str) == tid]
        if m.empty:
            continue
        h = _harmonise(pd.read_csv(p))
        for k in ["trip_id", "driver_id", "road_type", "session_label"]:
            h[k] = m.iloc[0][k] if k != "trip_id" else tid
        frames.append(h)
    sensors = pd.concat(frames, ignore_index=True)
    # traffic counts: run scripts/s04_vision.py --videos <root>/video first; it writes this cache
    cache = C.CACHE_DIR / "traffic_counts_real.parquet"
    counts = pd.read_parquet(cache) if cache.exists() else None
    return sensors, counts
