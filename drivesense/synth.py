"""Schema-matched SURROGATE of V-SenseDrive PK.

Why this exists
---------------
The real dataset (sensor logs + 85 GB of video) is hosted on Google Drive and
could not be downloaded in the build environment. To develop and test every
stage end-to-end, we generate a surrogate with the *same schema, scale and
label definitions* as the paper:

* 4 drivers / 4 vehicles (Mehran, Wagon R, Corolla, City), 47 trips, ~11 h
* 10 Hz IMU (accel, gyro, pitch) + 1 Hz GPS, two road types (secondary, highway)
* session labels = instructed behaviour of the trip (normal / aggressive / risky)
* 1 fps "YOLO cache" of per-frame traffic counts (car, motorcycle, truck, bus,
  person, bicycle) - the same table Stage 2 writes when run on real video.

Built-in assumptions (documented in docs/02_data_and_features.md): instructed
behaviour is only *partially* expressed (drivers told to be aggressive still
drive normally much of the time -> weak session labels); dense mixed traffic
makes even normal drivers brake and swerve more (the Pakistani-context effect
that the traffic-count features are meant to explain away).

ALL RESULTS ON THIS DATA ARE PIPELINE-VALIDATION RESULTS, NOT FINDINGS ABOUT
PAKISTANI DRIVERS. Re-run `python -m scripts.run_all --data real` on the real
dataset to obtain reportable numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

DRIVERS = {
    # id: (vehicle, speed_bias_kmh, brake_gain, yaw_gain)
    "D1": ("Suzuki Mehran VXR 2003", -4.0, 1.00, 1.10),
    "D2": ("Suzuki Wagon R 2017", 0.0, 1.10, 1.00),
    "D3": ("Toyota Corolla GLi 2012", 3.0, 0.95, 0.90),
    "D4": ("Honda City 2019 (auto)", 6.0, 1.20, 1.05),
}
ROUTES = {
    "secondary": dict(base_speed=42.0, lat0=33.6007, lon0=73.0679, density_mean=0.6, rough=0.75),
    "highway": dict(base_speed=72.0, lat0=33.6680, lon0=73.0750, density_mean=0.3, rough=0.45),
}
SESSION_MIX = {"normal": 0.47, "aggressive": 0.32, "risky": 0.21}
# probability that the driver is actually expressing a mode at a given time, by session
EXPRESSION = {
    "normal": {"calm": 0.90, "aggressive": 0.06, "risky": 0.04},
    "aggressive": {"calm": 0.45, "aggressive": 0.45, "risky": 0.10},
    "risky": {"calm": 0.45, "aggressive": 0.12, "risky": 0.43},
}


def _ou(n, mean, theta, sigma, rng, x0=None):
    x = np.empty(n)
    x[0] = mean if x0 is None else x0
    for i in range(1, n):
        x[i] = x[i - 1] + theta * (mean - x[i - 1]) + sigma * rng.standard_normal()
    return x


def _mode_sequence(n_s, session, rng, dwell_s=30):
    probs = EXPRESSION[session]
    modes, out = list(probs), []
    while len(out) < n_s:
        m = rng.choice(modes, p=list(probs.values()))
        out += [m] * max(5, int(rng.exponential(dwell_s)))
    return np.array(out[:n_s])


def _pulse(sig, t0, dur, amp, hz):
    i0, n = int(t0 * hz), max(1, int(dur * hz))
    if i0 >= len(sig):
        return
    shape = np.sin(np.linspace(0, np.pi, n)) ** 2
    sig[i0:i0 + n] += amp * shape[: len(sig) - i0]


def simulate_trip(trip_id, driver, road, session, minutes, rng):
    hz = C.SENSOR_HZ
    n_s = int(minutes * 60)
    n = n_s * hz
    t = np.arange(n) / hz
    veh, sbias, bgain, ygain = DRIVERS[driver]
    R = ROUTES[road]

    # traffic density (0..1), slowly varying
    dens_s = np.clip(_ou(n_s, R["density_mean"], 0.02, 0.06, rng), 0, 1)
    dens = np.repeat(dens_s, hz)
    mode_s = _mode_sequence(n_s, session, rng)
    mode = np.repeat(mode_s, hz)

    # target speed
    boost = np.select([mode == "aggressive", mode == "risky"], [16.0, 4.0], 0.0)
    target = R["base_speed"] * (1 - 0.55 * dens) + sbias + boost
    target += np.repeat(_ou(n_s, 0, 0.05, 1.5, rng), hz)          # natural variation
    risky_osc = (mode == "risky") * 7.0 * np.sin(2 * np.pi * t / rng.uniform(8, 14))
    target = np.clip(target + risky_osc, 0, 135)

    # speed dynamics (km/h); aggressive -> tighter control gain = sharper accel
    gain = np.where(mode == "aggressive", 0.06, np.where(mode == "risky", 0.045, 0.025))
    v = np.empty(n)
    v[0] = target[0]
    for i in range(1, n):
        v[i] = v[i - 1] + gain[i] * (target[i] - v[i - 1]) + 0.08 * rng.standard_normal()
    ax_extra = np.zeros(n)
    yaw = np.zeros(n)

    # ---- discrete events, Poisson per second
    for s in range(n_s):
        m, d = mode_s[s], dens_s[s]
        r_brake = 0.004 + 0.022 * d + (0.035 if m == "aggressive" else 0) + (0.025 if m == "risky" else 0)
        r_accel = 0.003 + (0.035 if m == "aggressive" else 0) + (0.01 if m == "risky" else 0)
        r_swerve = 0.006 + 0.03 * d * (road == "secondary") + (0.02 if m == "aggressive" else 0) + (0.035 if m == "risky" else 0)
        r_turn = 0.004 if road == "secondary" else 0.001
        if rng.random() < r_brake * bgain:
            # traffic-induced braking in normal mode is milder than late/aggressive braking
            amp = -rng.uniform(3.2, 4.5) if m == "calm" else -rng.uniform(3.8, 6.5)
            _pulse(ax_extra, s, rng.uniform(1.0, 2.0), amp, hz)
        if rng.random() < r_accel:
            _pulse(ax_extra, s, rng.uniform(1.0, 2.0), rng.uniform(2.8, 4.5), hz)
        if rng.random() < r_swerve * ygain:
            amp = rng.uniform(0.4, 0.75) if m == "calm" else rng.uniform(0.55, 1.25)
            _pulse(yaw, s, rng.uniform(0.8, 1.6), amp * rng.choice([-1, 1]), hz)
        if rng.random() < r_turn:
            _pulse(yaw, s, rng.uniform(3, 5), rng.uniform(0.5, 1.1) * rng.choice([-1, 1]), hz)

    # integrate extra accel into speed (m/s^2 -> km/h per sample)
    # speed deviation caused by event pulses, relaxing back to the controller target (tau = 3 s)
    decay = np.exp(-np.arange(int(12 * hz)) / (3.0 * hz))
    dv_events = np.convolve(ax_extra * 3.6 / hz, decay)[:n]
    v = np.clip(v + dv_events, 0, 140)

    ax = np.gradient(v / 3.6, 1 / hz)
    ax += R["rough"] * rng.standard_normal(n)
    yaw += 0.02 * rng.standard_normal(n)
    ay = (v / 3.6) * yaw + 0.3 * R["rough"] * rng.standard_normal(n)
    az = 0.5 * R["rough"] * rng.standard_normal(n)
    pitch = -0.035 * ax + 0.01 * rng.standard_normal(n)
    gyro_z = yaw
    gyro_y = 0.55 * yaw + 0.03 * rng.standard_normal(n)          # tilted phone mount: part of yaw shows on Y
    gyro_x = np.gradient(pitch, 1 / hz) * 0.2 + 0.02 * rng.standard_normal(n)

    # GPS path (1 Hz), heading follows integrated yaw
    heading = np.cumsum(yaw) / hz + rng.uniform(0, 2 * np.pi)
    dist = v / 3.6 / hz
    north = np.cumsum(dist * np.cos(heading))
    east = np.cumsum(dist * np.sin(heading))
    lat = R["lat0"] + north / 111_320
    lon = R["lon0"] + east / (111_320 * np.cos(np.radians(R["lat0"])))

    df = pd.DataFrame(dict(
        trip_id=trip_id, driver_id=driver, vehicle=veh, road_type=road, session_label=session,
        time_s=t, speed_kmh=v, accel_x=ax, accel_y=ay, accel_z=az,
        gyro_x=gyro_x, gyro_y=gyro_y, gyro_z=gyro_z, pitch=pitch, lat=lat, lon=lon,
        _mode=mode,
    ))
    gps_mask = (np.arange(n) % hz) != 0
    df.loc[gps_mask, ["lat", "lon"]] = np.nan          # GPS only at 1 Hz
    # occasional log gaps (paper mentions them): drop ~0.5 % of rows in short bursts
    for _ in range(int(n_s / 300)):
        i0 = rng.integers(0, n - 30)
        df = df.drop(index=range(i0, i0 + rng.integers(5, 30)), errors="ignore")

    # 1 fps traffic counts = what Stage 2 caches from real video
    lam = dens_s
    sec = road == "secondary"
    counts = pd.DataFrame(dict(
        trip_id=trip_id, frame_s=np.arange(n_s),
        car=rng.poisson(1.0 + 5.0 * lam),
        motorcycle=rng.poisson((1.0 + 6.0 * lam) if sec else (0.4 + 2.0 * lam)),
        truck=rng.poisson(0.15 if sec else 0.5 + 0.8 * lam),
        bus=rng.poisson(0.1 + 0.4 * lam),
        person=rng.poisson(0.8 * lam if sec else 0.1 * lam),
        bicycle=rng.poisson(0.1 * lam),
    ))
    return df.reset_index(drop=True), counts


def generate(seed=C.SEED, n_trips=47, total_hours=11.0):
    rng = np.random.default_rng(seed)
    drivers = list(DRIVERS)
    sessions = rng.choice(list(SESSION_MIX), size=n_trips, p=list(SESSION_MIX.values()))
    # make sure every driver has every session type at least once
    plan = []
    for i in range(n_trips):
        d = drivers[i % 4]
        s = list(SESSION_MIX)[(i // 4) % 3] if i < 12 else sessions[i]
        road = "secondary" if rng.random() < 0.55 else "highway"
        plan.append((f"T{i + 1:02d}", d, road, s))
    minutes = rng.uniform(8, 22, n_trips)
    minutes *= total_hours * 60 / minutes.sum()
    frames, counts = [], []
    for (tid, d, road, s), m in zip(plan, minutes):
        f, c = simulate_trip(tid, d, road, s, m, rng)
        frames.append(f)
        counts.append(c)
    return pd.concat(frames, ignore_index=True), pd.concat(counts, ignore_index=True)


if __name__ == "__main__":
    C.DATA_DIR.mkdir(exist_ok=True, parents=True)
    sensors, counts = generate()
    sensors.to_parquet(C.DATA_DIR / "surrogate_sensors.parquet")
    counts.to_parquet(C.DATA_DIR / "surrogate_traffic_counts.parquet")
    print(sensors.shape, counts.shape, sensors.trip_id.nunique(), "trips",
          round(sensors.groupby("trip_id").time_s.max().sum() / 3600, 2), "h")
