"""Stage 3 - supervised classifier + VAE late fusion + abstention.

RiskModel
  1. XGBoost multi-class classifier on concatenated [sensor | traffic] features
     (balanced sample weights, 3 classes normal/aggressive/risky).
  2. VAE anomaly scorer trained on the training drivers' NORMAL windows.
  3. Late fusion:  s = (1-w) * s_clf + w * a,  s_clf = 0.5 p_aggr + 1.0 p_risky
     level = low if s < t1, medium if s < t2, else high.
     (w, t1, t2) are tuned by macro-F1 on *inner* leave-one-driver-out
     predictions over the training drivers only (nested; no test leakage).
  4. Abstention ("refer to human") when the input fails quality checks, looks
     out-of-distribution, or the classifier is unsure and the VAE is not alarmed.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .vae import VAEAnomalyScorer

CLS = C.CLASSES
IDX = {c: i for i, c in enumerate(CLS)}


def macro_f1(y, p, k=3):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def clf_score(P):
    return 0.5 * P[:, 1] + 1.0 * P[:, 2]


def levels_from_score(s, t1, t2):
    return np.where(s < t1, 0, np.where(s < t2, 1, 2))


def tune_fusion(P, a, y, w_grid=None):
    w_grid = C.FUSION_W_GRID if w_grid is None else w_grid
    best = (-1, 0.0, 0.25, 0.6)
    sc = clf_score(P)
    for w in w_grid:
        s = (1 - w) * sc + w * a
        for t1, t2 in itertools.combinations(C.FUSION_T_GRID, 2):
            f = macro_f1(y, levels_from_score(s, t1, t2))
            if f > best[0] + 1e-9:
                best = (f, w, t1, t2)
    return dict(f1=best[0], w=best[1], t1=best[2], t2=best[3])


class RiskModel:
    def __init__(self, feature_cols, use_vae=True, tune=True, xgb_params=None, vae_params=None,
                 seed=C.SEED, vae_features=None):
        self.features = list(feature_cols)
        # VAE models driving kinematics only (design decision D3.4): traffic counts are context,
        # not behaviour, and including them lowered anomaly AUROC in pilot runs.
        from .features import SENSOR_FEATURES
        self.vae_features = list(vae_features or [f for f in self.features if f in SENSOR_FEATURES])
        self._vae_idx = [self.features.index(f) for f in self.vae_features]
        self.use_vae = use_vae
        self.tune = tune
        self.xgb_params = dict(C.XGB_PARAMS, **(xgb_params or {}))
        self.vae_params = vae_params
        self.seed = seed
        self.fusion = dict(w=0.0, t1=0.25, t2=0.6)

    # -------------------------------------------------- fitting pieces
    def _fit_clf(self, X, y):
        m = xgb.XGBClassifier(**self.xgb_params, random_state=self.seed)
        m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return m

    def _fit_vae(self, X, y):
        return VAEAnomalyScorer(self.vae_params, self.seed).fit(X[y == 0][:, self._vae_idx])

    def fit(self, W: pd.DataFrame, label_col: str):
        X = W[self.features].to_numpy(dtype=float)
        y = W[label_col].map(IDX).to_numpy()
        self.clf = self._fit_clf(X, y)
        self.vae = self._fit_vae(X, y) if self.use_vae else None
        # training-data statistics for OOD detection
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        if self.tune:
            P_oof, a_oof, y_oof = [], [], []
            for d in W.driver_id.unique():           # inner leave-one-driver-out
                tr, va = (W.driver_id != d).to_numpy(), (W.driver_id == d).to_numpy()
                clf = self._fit_clf(X[tr], y[tr])
                P_oof.append(clf.predict_proba(X[va]))
                a_oof.append(self._fit_vae(X[tr], y[tr]).score(X[va][:, self._vae_idx]) if self.use_vae else np.zeros(va.sum()))
                y_oof.append(y[va])
            P_oof, a_oof, y_oof = map(np.concatenate, (P_oof, a_oof, y_oof))
            grid = C.FUSION_W_GRID if self.use_vae else [0.0]
            self.fusion = tune_fusion(P_oof, a_oof, y_oof, grid)
            self._oof = dict(P=P_oof, a=a_oof, y=y_oof)
        return self

    # -------------------------------------------------- inference
    def predict(self, W: pd.DataFrame) -> pd.DataFrame:
        X = W[self.features].to_numpy(dtype=float)
        P = self.clf.predict_proba(X)
        a = self.vae.score(X[:, self._vae_idx]) if self.vae is not None else np.zeros(len(X))
        w, t1, t2 = self.fusion["w"], self.fusion["t1"], self.fusion["t2"]
        s = (1 - w) * clf_score(P) + w * a
        # decision rule (D3.7): 'fused' = ordinal late fusion; 'argmax' = plain classifier decision
        lvl = levels_from_score(s, t1, t2) if getattr(self, "decision", "fused") == "fused" else P.argmax(1)
        z = np.abs((X - self.mu) / self.sd)
        out = pd.DataFrame(dict(p_normal=P[:, 0], p_aggressive=P[:, 1], p_risky=P[:, 2],
                                anomaly=a, fused_score=s, pred=lvl, clf_argmax=P.argmax(1),
                                confidence=P.max(1), max_z=np.nan_to_num(z).max(1)), index=W.index)
        return out


def abstain_reason(row_quality: dict, pred_row, min_conf=C.ABSTAIN_MIN_CONF):
    """Return None (no abstention) or a short machine-readable reason."""
    if row_quality.get("valid_frac", 1.0) < C.MIN_VALID_FRAC:
        return "insufficient_sensor_data"
    if pred_row["max_z"] > C.OOD_Z_MAX:
        return "out_of_distribution_input"
    if pred_row["confidence"] < min_conf and pred_row["anomaly"] < 0.9:
        return "low_confidence"
    return None
