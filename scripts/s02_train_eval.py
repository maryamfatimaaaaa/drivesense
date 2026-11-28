"""Stage 3 evaluation: leave-one-driver-out (LODO), baselines, ablations, abstention, fairness.

Writes results/classification.json, results/*.csv, results/figures/*.png and
models/risk_model_{session,rule}.pkl (final models trained on all 4 drivers).
"""
import json
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from drivesense import config as C, features as F
from drivesense.models import IDX, RiskModel, abstain_reason

FIG = C.RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ALL = F.SENSOR_FEATURES + F.TRAFFIC_FEATURES
REGIMES = {"session": "session_label", "rule": "rule_label"}


def per_class_f1(y, p):
    return [round(x, 3) for x in f1_score(y, p, average=None, labels=[0, 1, 2], zero_division=0)]


def lodo_sklearn(W, label, feats, make):
    y_all, p_all = np.zeros(len(W), int), np.zeros(len(W), int)
    for d in sorted(W.driver_id.unique()):
        tr, te = (W.driver_id != d).to_numpy(), (W.driver_id == d).to_numpy()
        y = W.loc[tr, label].map(IDX).to_numpy()
        m = make()
        X = W.loc[tr, feats].to_numpy(float)
        try:
            m.fit(X, y, **({"logisticregression__sample_weight": compute_sample_weight("balanced", y)} if hasattr(m, "steps") else {"sample_weight": compute_sample_weight("balanced", y)}))
        except TypeError:
            m.fit(X, y)
        p_all[te] = m.predict(W.loc[te, feats].to_numpy(float))
        y_all[te] = W.loc[te, label].map(IDX).to_numpy()
    return y_all, p_all


def lodo_risk(W, label, feats, use_vae, tune):
    out = []
    fus = {}
    for d in sorted(W.driver_id.unique()):
        tr, te = W[W.driver_id != d], W[W.driver_id == d]
        m = RiskModel(feats, use_vae=use_vae, tune=tune).fit(tr, label)
        p = m.predict(te)
        p["y"] = te[label].map(IDX).to_numpy()
        p["driver_id"], p["road_type"], p["valid_frac"] = te.driver_id.values, te.road_type.values, te.valid_frac.values
        if "_true_mode" in te:
            p["_true_mode"] = te["_true_mode"].values
        out.append(p)
        fus[d] = {k: m.fusion[k] for k in ("w", "t1", "t2")}
    return pd.concat(out), fus


def summarize(y, p):
    return dict(macro_f1=round(f1_score(y, p, average="macro"), 3),
                accuracy=round(float((y == p).mean()), 3), per_class_f1=per_class_f1(y, p))


def main():
    t0 = time.time()
    W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
    W = W[W.valid_frac >= C.MIN_VALID_FRAC].reset_index(drop=True)
    res = dict(n_windows=len(W), regimes={})
    oof_store = {}
    for rname, label in REGIMES.items():
        R = {}
        y_true = W[label].map(IDX).to_numpy()
        maj = np.full(len(W), np.bincount(y_true).argmax())
        R["majority_class"] = summarize(y_true, maj)
        y, p = lodo_sklearn(W, label, ALL, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)))
        R["logreg_sensor+traffic"] = summarize(y, p)
        y, p = lodo_sklearn(W, label, ALL, lambda: RandomForestClassifier(300, min_samples_leaf=3, n_jobs=2, random_state=C.SEED))
        R["random_forest_sensor+traffic"] = summarize(y, p)
        configs = [
            ("xgb_sensor_only", F.SENSOR_FEATURES, False, False, "clf_argmax"),
            ("xgb_sensor+traffic", ALL, False, False, "clf_argmax"),
            ("xgb_sensor+traffic+tuned_thresholds", ALL, False, True, "pred"),
            ("xgb_sensor_only+VAE_fusion", F.SENSOR_FEATURES, True, True, "pred"),
            ("FULL: xgb_sensor+traffic+VAE_fusion", ALL, True, True, "pred"),
        ]
        anomaly_auc = {}
        for name, feats, use_vae, tune, col in configs:
            ts = time.time()
            P, fus = lodo_risk(W, label, feats, use_vae, tune)
            R[name] = summarize(P.y.to_numpy(), P[col].to_numpy()) | {"fusion_params_per_fold": fus,
                                                                        "seconds": round(time.time() - ts, 1)}
            if use_vae:
                anomaly_auc[name] = round(roc_auc_score(P.y > 0, P.anomaly), 3)
            print(rname, name, R[name]["macro_f1"], f"{time.time() - ts:.0f}s", flush=True)
            if name.startswith("FULL") or name == "xgb_sensor_only":
                oof_store[(rname, name)] = P
        R["vae_anomaly_auroc_normal_vs_not"] = anomaly_auc
        Pf = oof_store[(rname, "FULL: xgb_sensor+traffic+VAE_fusion")]
        R["confusion_matrix_full"] = confusion_matrix(Pf.y, Pf.pred, labels=[0, 1, 2]).tolist()
        res["regimes"][rname] = R

    # ----------------------------------------------------------- abstention / selective prediction
    sel = {}
    for rname in REGIMES:
        P = oof_store[(rname, "FULL: xgb_sensor+traffic+VAE_fusion")]
        rows = []
        for tau in [0.0, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]:
            keep = np.array([abstain_reason(dict(valid_frac=r.valid_frac), r, min_conf=tau) is None for _, r in P.iterrows()])
            rows.append(dict(tau=tau, coverage=round(keep.mean(), 3),
                             macro_f1_answered=round(f1_score(P.y[keep], P.pred[keep], average="macro"), 3) if keep.any() else None,
                             accuracy_answered=round(float((P.y[keep] == P.pred[keep]).mean()), 3) if keep.any() else None,
                             high_risk_missed_rate=round(float(((P.y == 2) & (P.pred == 0) & keep).sum() / max(1, (P.y == 2).sum())), 3)))
        sel[rname] = rows
    res["selective_prediction"] = sel

    # ----------------------------------------------------------- fairness slices (session regime, full vs sensor-only)
    fair = {}
    for rname in REGIMES:
        for name in ["xgb_sensor_only", "FULL: xgb_sensor+traffic+VAE_fusion"]:
            P = oof_store[(rname, name)]
            col = "clf_argmax" if name == "xgb_sensor_only" else "pred"
            sl = {}
            for key in ["driver_id", "road_type"]:
                for g, grp in P.groupby(key):
                    normal = grp.y == 0
                    sl[f"{key}={g}"] = dict(
                        n=int(len(grp)), macro_f1=round(f1_score(grp.y, grp[col], average="macro"), 3),
                        flag_rate_medium_or_high=round(float((grp[col] > 0).mean()), 3),
                        false_flag_rate_on_normal=round(float((grp[col][normal] > 0).mean()), 3) if normal.any() else None)
            f1s = [v["macro_f1"] for k, v in sl.items() if k.startswith("driver")]
            ffr = [v["false_flag_rate_on_normal"] for k, v in sl.items() if k.startswith("road")]
            sl["_gap_driver_macro_f1"] = round(max(f1s) - min(f1s), 3)
            sl["_gap_road_false_flag_rate"] = round(max(ffr) - min(ffr), 3)
            fair[f"{rname}|{name}"] = sl
    res["fairness"] = fair

    # surrogate-only diagnostic: agreement with the latent expressed behaviour
    P = oof_store[("session", "FULL: xgb_sensor+traffic+VAE_fusion")]
    if "_true_mode" in P:
        tm = P["_true_mode"].map({"calm": 0, "aggressive": 1, "risky": 2}).to_numpy()
        res["surrogate_diagnostic_macro_f1_vs_expressed_behaviour"] = round(f1_score(tm, P.pred, average="macro"), 3)

    # ----------------------------------------------------------- final models on all drivers
    C.MODELS_DIR.mkdir(exist_ok=True)
    for rname, label in REGIMES.items():
        m = RiskModel(ALL, use_vae=True, tune=True).fit(W, label)
        m._oof = None
        # D3.7: ordinal fusion for session labels; plain argmax for rule labels (fusion hurt in LODO)
        m.decision = "fused" if rname == "session" else "argmax"
        pickle.dump(m, open(C.MODELS_DIR / f"risk_model_{rname}.pkl", "wb"))
        res["regimes"][rname]["final_model_fusion"] = {k: m.fusion[k] for k in ("w", "t1", "t2")}
        res["regimes"][rname]["final_vae_epochs"] = m.vae.epochs_trained
        if rname == "session":
            h = pd.DataFrame(m.vae.history)
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(h.epoch, h.val_rec, label="val reconstruction")
            ax.plot(h.epoch, h.val_kl, label="val KL")
            ax.set_xlabel("epoch"); ax.set_title("VAE training (normal windows)"); ax.legend()
            fig.tight_layout(); fig.savefig(FIG / "vae_training.png", dpi=150); plt.close(fig)
            imp = pd.Series(m.clf.feature_importances_, index=ALL).sort_values().tail(15)
            fig, ax = plt.subplots(figsize=(5, 4))
            imp.plot.barh(ax=ax, color="#2E6F95"); ax.set_title("XGBoost gain importance (session model)")
            fig.tight_layout(); fig.savefig(FIG / "xgb_importance.png", dpi=150); plt.close(fig)

    # ----------------------------------------------------------- figures
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, rname in zip(axes, REGIMES):
        R = res["regimes"][rname]
        names = ["majority_class", "logreg_sensor+traffic", "random_forest_sensor+traffic", "xgb_sensor_only",
                 "xgb_sensor+traffic", "xgb_sensor+traffic+tuned_thresholds", "xgb_sensor_only+VAE_fusion",
                 "FULL: xgb_sensor+traffic+VAE_fusion"]
        vals = [R[n]["macro_f1"] for n in names]
        short = ["majority", "logreg", "RF", "XGB sensor", "XGB +traffic", "+thresholds", "XGB sensor+VAE", "FULL"]
        ax.barh(short, vals, color=["#bbb"] * 3 + ["#7FA7C9"] * 4 + ["#1F4E79"])
        for i, v in enumerate(vals):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, 1); ax.set_title(f"{rname} labels - macro-F1 (LODO)")
    fig.tight_layout(); fig.savefig(FIG / "ablation_macro_f1.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.4))
    for rname in REGIMES:
        s = pd.DataFrame(sel[rname])
        ax.plot(s.coverage, s.macro_f1_answered, "o-", label=f"{rname} labels")
    ax.set_xlabel("coverage (share of windows answered)"); ax.set_ylabel("macro-F1 on answered")
    ax.set_title("Abstention: quality vs coverage"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "selective_prediction.png", dpi=150); plt.close(fig)

    res["total_seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(C.RESULTS_DIR / "classification.json", "w"), indent=1)
    for (rname, name), P in oof_store.items():
        P.to_csv(C.RESULTS_DIR / f"oof_{rname}_{'full' if name.startswith('FULL') else 'sensor_only'}.csv", index=False)
    print("done", res["total_seconds"], "s")


if __name__ == "__main__":
    main()
