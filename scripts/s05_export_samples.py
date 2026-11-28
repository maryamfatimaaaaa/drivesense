"""Export short demo segments (60 s sensor CSV + matching traffic-count CSV) for the Gradio app."""
import pandas as pd

from drivesense import config as C

OUT = C.ROOT / "samples"


def main():
    OUT.mkdir(exist_ok=True)
    s = pd.read_parquet(C.DATA_DIR / "surrogate_sensors.parquet")
    c = pd.read_parquet(C.DATA_DIR / "surrogate_traffic_counts.parquet")
    W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
    picks = []
    for lab, road in [("risky", "secondary"), ("aggressive", "highway"), ("normal", "secondary"), ("normal", "highway")]:
        grp = W[(W.session_label == lab) & (W.road_type == road)]
        # choose the 60 s stretch with the most events (risky/aggressive) or fewest (normal)
        score = (grp.hard_brake_count + grp.swerve_count + grp.sudden_accel_count).rolling(6).sum()
        i = score.idxmax() if lab != "normal" else score.idxmin()
        r = W.loc[i]
        picks.append((f"{lab}_{road}", r.trip_id, r.t_start - 50))
    cols = ["time_s", "speed_kmh", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "pitch", "lat", "lon"]
    for name, tid, t0 in picks:
        seg = s[(s.trip_id == tid) & (s.time_s >= t0) & (s.time_s < t0 + 60)].copy()
        seg["time_s"] -= t0
        seg[["road_type"] + cols].assign(road_type=seg.road_type.iat[0]).to_csv(OUT / f"{name}_sensors.csv", index=False)
        cc = c[(c.trip_id == tid) & (c.frame_s >= t0) & (c.frame_s < t0 + 60)].copy()
        cc["frame_s"] -= int(t0)
        cc.drop(columns="trip_id").to_csv(OUT / f"{name}_traffic.csv", index=False)
        print(name, tid, t0, len(seg))
    # a corrupted segment to demonstrate abstention (sensor dropout + spike)
    seg = s[(s.trip_id == picks[0][1])].iloc[:600].copy()
    seg["time_s"] -= seg.time_s.iat[0]
    seg = seg[~seg.time_s.between(12, 19.5)]                       # 75 % dropout in window 2
    seg.loc[seg.time_s.between(41, 42), "accel_x"] = 60.0           # impossible spike -> OOD in window 5
    seg[["road_type"] + cols].to_csv(OUT / "corrupted_sensors.csv", index=False)


if __name__ == "__main__":
    main()
