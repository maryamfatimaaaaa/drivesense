"""Stage 1 runner: load sensor data (+ cached traffic counts), build 10 s windows, cache them.

    python -m scripts.s01_build_windows --data surrogate      # default
    python -m scripts.s01_build_windows --data real --root /path/to/V-SenseDrive
"""
import argparse
import json

import pandas as pd

from drivesense import config as C, features as F, synth
from drivesense.loader import load_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["surrogate", "real"], default="surrogate")
    ap.add_argument("--root", default=None, help="root folder of the real V-SenseDrive download")
    a = ap.parse_args()
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if a.data == "surrogate":
        sp, cp = C.DATA_DIR / "surrogate_sensors.parquet", C.DATA_DIR / "surrogate_traffic_counts.parquet"
        if not sp.exists():
            s, c = synth.generate()
            s.to_parquet(sp)
            c.to_parquet(cp)
        sensors, counts = pd.read_parquet(sp), pd.read_parquet(cp)
    else:
        sensors, counts = load_real(a.root)
    W, E = F.build_windows(sensors, counts)
    W.to_parquet(C.CACHE_DIR / "windows.parquet")
    json.dump(E, open(C.CACHE_DIR / "events.json", "w"))
    stats = dict(
        data=a.data, n_rows=len(sensors), n_trips=int(sensors.trip_id.nunique()),
        hours=round(float(sensors.groupby("trip_id").time_s.max().sum() / 3600), 2),
        n_windows=len(W), n_windows_valid=int((W.valid_frac >= C.MIN_VALID_FRAC).sum()),
        windows_per_driver=W.driver_id.value_counts().sort_index().to_dict(),
        windows_per_road=W.road_type.value_counts().to_dict(),
        session_label_dist=W.session_label.value_counts(normalize=True).round(3).to_dict(),
        rule_label_dist=W.rule_label.value_counts(normalize=True).round(3).to_dict(),
        n_events=sum(len(v) for v in E.values()),
    )
    C.RESULTS_DIR.mkdir(exist_ok=True)
    json.dump(stats, open(C.RESULTS_DIR / "data_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
