"""Retrain ONLY the two deployed models on this machine (~3-5 min on CPU).

Use after installing on a new computer, so the saved models match YOUR library versions:
    python -m scripts.retrain_final
(The full evaluation is `python -m scripts.run_all`, ~20 min.)
"""
import pickle

import pandas as pd

from drivesense import config as C, features as F
from drivesense.models import RiskModel

W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
W = W[W.valid_frac >= C.MIN_VALID_FRAC].reset_index(drop=True)
for name, label in {"session": "session_label", "rule": "rule_label"}.items():
    print(f"training {name} model ...", flush=True)
    m = RiskModel(F.SENSOR_FEATURES + F.TRAFFIC_FEATURES, use_vae=True, tune=True).fit(W, label)
    m._oof = None
    m.decision = "fused" if name == "session" else "argmax"
    pickle.dump(m, open(C.MODELS_DIR / f"risk_model_{name}.pkl", "wb"))
    print(name, "fusion:", {k: m.fusion[k] for k in ("w", "t1", "t2")})
print("done - now run: python app.py")
