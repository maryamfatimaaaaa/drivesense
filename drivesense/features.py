"""Stage 1 - windowing, sensor features, event detection and rule-based labels.

Input: a harmonised sensor table (one row per IMU sample) with columns
    trip_id, driver_id, road_type, session_label, time_s, speed_kmh,
    accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z, pitch, lat, lon
(see drivesense/loader.py for the adapter from the raw V-SenseDrive export).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

SENSOR_FEATURES = [
    "speed_mean", "speed_std", "speed_max", "speed_min", "speed_cv",
    "ax_min", "ax_max", "ax_std", "accel_mag_mean", "accel_mag_max", "ay_abs_max",
    "yaw_abs_mean", "yaw_abs_max", "yaw_std", "pitch_abs_max",
    "jerk_abs_mean", "jerk_abs_max", "jerk_p95",
    "hard_brake_count", "sudden_accel_count", "swerve_count",
    "heading_change_deg", "frac_over_limit", "is_highway",
]
TRAFFIC_FEATURES = ["tc_car", "tc_motorcycle", "tc_truck", "tc_bus", "tc_person",
                    "tc_total_vehicles", "tc_two_wheeler_ratio"]
QUALITY_COLS = ["valid_frac", "gps_points"]


# ------------------------------------------------------------------ events
def _episodes(mask: np.ndarray, t: np.ndarray, min_dur: float, merge_gap: float):
    """Return list of (t_start, t_end, idx_start, idx_end) for runs of True."""
    if not mask.any():
        return []
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    runs = list(zip(idx[::2], idx[1::2] - 1))
    merged = []
    for a, b in runs:
        if merged and t[a] - t[merged[-1][1]] <= merge_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(t[a], t[b], a, b) for a, b in merged if t[b] - t[a] + 1 / C.SENSOR_HZ >= min_dur]


def detect_events(w: pd.DataFrame) -> list[dict]:
    """Threshold-based events with timestamps relative to window start."""
    t = w["time_s"].to_numpy()
    t0 = t[0]
    ax, yaw, v = w["accel_x"].to_numpy(), w["gyro_z"].to_numpy(), w["speed_kmh"].to_numpy()
    ev = []
    for kind, mask, val in [
        ("hard_brake", ax < C.HARD_BRAKE_MS2, ax),
        ("sudden_acceleration", ax > C.SUDDEN_ACCEL_MS2, ax),
        ("swerve", (np.abs(yaw) > C.SWERVE_YAW_RADS) & (v > C.SWERVE_MIN_SPEED), yaw),
    ]:
        for ts, te, a, b in _episodes(mask, t, C.EVENT_MIN_DUR_S, C.EVENT_MERGE_GAP_S):
            seg = val[a:b + 1]
            peak = seg.min() if kind == "hard_brake" else (seg.max() if kind == "sudden_acceleration" else seg[np.abs(seg).argmax()])
            ev.append(dict(type=kind, t_start=round(ts - t0, 1), t_end=round(te - t0, 1),
                           peak=round(float(peak), 2),
                           unit="m/s^2" if kind != "swerve" else "rad/s",
                           speed_kmh=round(float(v[a]), 1)))
    return sorted(ev, key=lambda e: e["t_start"])


# ------------------------------------------------------------------ rule labels (paper Table 5)
def row_rule_labels(df: pd.DataFrame) -> pd.Series:
    R = C.RULES
    v, ax, pitch = df["speed_kmh"], df["accel_x"], df["pitch"]
    jx = df["jerk_x"]
    jmag = df["jerk_mag"]
    gy, gz = df["gyro_y"].abs(), df["gyro_z"].abs()
    speeding = v > R["speeding_kmh"]
    sudden = (jx.abs() > R["jerk_x"]) & (ax > R["accel_x"]) & (pitch < -R["pitch"])
    hard = (jx.abs() > R["jerk_x"]) & (ax < -R["accel_x"]) & (pitch > R["pitch"])
    drift = (gy > R["lane_drift_gyro_y"]) & v.between(*R["lane_drift_speed"])
    sharp = (gy > R["sharp_turn_gyro"]) | (gz > R["sharp_turn_gyro"])
    incons = (jmag > R["inconsistent_jerk"]) & (ax.abs() < R["inconsistent_ax_eps"]) & v.between(*R["inconsistent_speed"])
    lab = np.where(sharp | incons, "risky", np.where(speeding | sudden | hard | drift, "aggressive", "normal"))
    return pd.Series(lab, index=df.index)


def window_rule_label(row_labels: pd.Series) -> str:
    frac = row_labels.value_counts(normalize=True)
    if frac.get("risky", 0) >= C.RULE_WINDOW_RISKY_FRAC:
        return "risky"
    if frac.get("aggressive", 0) >= C.RULE_WINDOW_AGGR_FRAC:
        return "aggressive"
    return "normal"


# ------------------------------------------------------------------ features
def _heading_change(lat, lon):
    ok = ~(np.isnan(lat) | np.isnan(lon))
    lat, lon = np.radians(lat[ok]), np.radians(lon[ok])
    if len(lat) < 3:
        return 0.0
    y = np.sin(np.diff(lon)) * np.cos(lat[1:])
    x = np.cos(lat[:-1]) * np.sin(lat[1:]) - np.sin(lat[:-1]) * np.cos(lat[1:]) * np.cos(np.diff(lon))
    brg = np.degrees(np.arctan2(y, x))
    d = (np.diff(brg) + 180) % 360 - 180
    return float(np.abs(d).sum())


def window_features(w: pd.DataFrame, road_type: str) -> dict:
    v, ax = w["speed_kmh"].to_numpy(), w["accel_x"].to_numpy()
    ay, az = w["accel_y"].to_numpy(), w["accel_z"].to_numpy()
    yaw = w["gyro_z"].to_numpy()
    jerk = w["jerk_x"].to_numpy()
    mag = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    ev = detect_events(w)
    limit = C.SPEED_LIMIT_KMH.get(road_type, 50)
    f = dict(
        speed_mean=v.mean(), speed_std=v.std(), speed_max=v.max(), speed_min=v.min(),
        speed_cv=v.std() / (v.mean() + 1.0),
        ax_min=ax.min(), ax_max=ax.max(), ax_std=ax.std(),
        accel_mag_mean=mag.mean(), accel_mag_max=mag.max(), ay_abs_max=np.abs(ay).max(),
        yaw_abs_mean=np.abs(yaw).mean(), yaw_abs_max=np.abs(yaw).max(), yaw_std=yaw.std(),
        pitch_abs_max=np.abs(w["pitch"].to_numpy()).max(),
        jerk_abs_mean=np.abs(jerk).mean(), jerk_abs_max=np.abs(jerk).max(),
        jerk_p95=np.percentile(np.abs(jerk), 95),
        hard_brake_count=sum(e["type"] == "hard_brake" for e in ev),
        sudden_accel_count=sum(e["type"] == "sudden_acceleration" for e in ev),
        swerve_count=sum(e["type"] == "swerve" for e in ev),
        heading_change_deg=_heading_change(w["lat"].to_numpy(), w["lon"].to_numpy()),
        frac_over_limit=float((v > limit).mean()),
        is_highway=float(road_type == "highway"),
    )
    return {k: float(np.round(val, 4)) for k, val in f.items()}, ev


def add_derivatives(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["trip_id", "time_s"]).copy()
    g = df.groupby("trip_id", sort=False)
    dt = g["time_s"].diff().clip(lower=1 / C.SENSOR_HZ)
    df["jerk_x"] = (g["accel_x"].diff() / dt).fillna(0.0)
    jy = (g["accel_y"].diff() / dt).fillna(0.0)
    jz = (g["accel_z"].diff() / dt).fillna(0.0)
    df["jerk_mag"] = np.sqrt(df["jerk_x"] ** 2 + jy ** 2 + jz ** 2)
    return df


def traffic_window_features(counts: pd.DataFrame | None, trip_id: str, t0: float, t1: float) -> dict:
    keys = ["car", "motorcycle", "truck", "bus", "person"]
    if counts is None:
        return {f"tc_{k}": np.nan for k in keys} | {"tc_total_vehicles": np.nan, "tc_two_wheeler_ratio": np.nan}
    c = counts[(counts.trip_id == trip_id) & (counts.frame_s >= t0) & (counts.frame_s < t1)]
    if c.empty:
        return {f"tc_{k}": np.nan for k in keys} | {"tc_total_vehicles": np.nan, "tc_two_wheeler_ratio": np.nan}
    m = {f"tc_{k}": float(c[k].mean()) for k in keys}
    veh = m["tc_car"] + m["tc_motorcycle"] + m["tc_truck"] + m["tc_bus"]
    m["tc_total_vehicles"] = veh
    m["tc_two_wheeler_ratio"] = m["tc_motorcycle"] / veh if veh > 0 else 0.0
    return {k: round(v, 3) for k, v in m.items()}


def build_windows(sensors: pd.DataFrame, counts: pd.DataFrame | None = None):
    """Segment every trip into 10 s windows. Returns (features_df, events_dict)."""
    df = add_derivatives(sensors)
    df["rule_row"] = row_rule_labels(df)
    rows, events = [], {}
    expected = C.WINDOW_S * C.SENSOR_HZ
    for tid, trip in df.groupby("trip_id", sort=False):
        meta = trip.iloc[0]
        trip_counts = counts[counts.trip_id == tid] if counts is not None else None
        win_idx = (trip["time_s"] // C.WINDOW_S).astype(int)
        for k, w in trip.groupby(win_idx):
            valid = len(w) / expected
            if len(w) < 10:
                continue
            feats, ev = window_features(w, meta.road_type)
            wid = f"{tid}_w{k:03d}"
            t0, t1 = k * C.WINDOW_S, (k + 1) * C.WINDOW_S
            row = dict(window_id=wid, trip_id=tid, driver_id=meta.driver_id, road_type=meta.road_type,
                       t_start=t0, session_label=meta.session_label,
                       rule_label=window_rule_label(w["rule_row"]),
                       valid_frac=round(min(valid, 1.0), 3),
                       gps_points=int(w["lat"].notna().sum()))
            if "_mode" in w:   # surrogate only: ground-truth expressed behaviour (never used as a feature)
                row["_true_mode"] = w["_mode"].mode().iat[0]
            row.update(feats)
            row.update(traffic_window_features(trip_counts, tid, t0, t1))
            rows.append(row)
            events[wid] = ev
    return pd.DataFrame(rows), events
