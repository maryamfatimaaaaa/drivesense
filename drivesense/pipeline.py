"""End-to-end inference: window -> risk level -> evidence -> RAG -> LLM -> guardrails -> report."""
from __future__ import annotations

import json
import pickle
import re
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from . import config as C
from . import features as F
from .guardrails import allowed_numbers, typed_numbers, validate
from .llm import LEVEL_EN, TemplateGenerator, get_provider
from .models import abstain_reason
from .rag import RuleRetriever

LEVELS = ["low", "medium", "high"]
NICE = {
    "speed_mean": "mean speed (km/h)", "speed_std": "speed std (km/h)", "speed_max": "max speed (km/h)",
    "speed_min": "min speed (km/h)", "speed_cv": "speed variability", "ax_min": "strongest deceleration (m/s^2)",
    "ax_max": "strongest acceleration (m/s^2)", "ax_std": "longitudinal accel std", "accel_mag_mean": "mean accel magnitude",
    "accel_mag_max": "max accel magnitude", "ay_abs_max": "max lateral accel", "yaw_abs_mean": "mean yaw rate",
    "yaw_abs_max": "max yaw rate (rad/s)", "yaw_std": "yaw rate std", "pitch_abs_max": "max pitch",
    "jerk_abs_mean": "mean jerk", "jerk_abs_max": "max jerk", "jerk_p95": "95th pct jerk",
    "hard_brake_count": "hard-brake count", "sudden_accel_count": "sudden-acceleration count", "swerve_count": "swerve count",
    "heading_change_deg": "GPS heading change (deg)", "frac_over_limit": "share of time over limit", "is_highway": "highway road",
    "tc_car": "cars per frame", "tc_motorcycle": "motorcycles per frame", "tc_truck": "trucks per frame",
    "tc_bus": "buses per frame", "tc_person": "pedestrians per frame", "tc_total_vehicles": "vehicles per frame",
    "tc_two_wheeler_ratio": "share of two-wheelers",
}
EVIDENCE_FEATURES = ["speed_mean", "speed_std", "speed_max", "ax_min", "ax_max", "yaw_abs_max",
                     "hard_brake_count", "sudden_accel_count", "swerve_count", "heading_change_deg"]


class DriveSense:
    def __init__(self, model_path=C.MODELS_DIR / "risk_model_session.pkl", provider="template"):
        with open(model_path, "rb") as fh:
            self.model = pickle.load(fh)
        self.retriever = RuleRetriever()
        self.set_provider(provider)

    def set_provider(self, name):
        try:
            self.provider = get_provider(name)
        except Exception as e:  # missing key -> offline writer, recorded in the report
            self.provider, self.provider_error = TemplateGenerator(), str(e)
        else:
            self.provider_error = None

    # ---------------------------------------------------------------- evidence
    def build_evidence(self, row: pd.Series, events: list, pred: pd.Series, has_video: bool) -> dict:
        X = row[self.model.features].to_numpy(dtype=float).reshape(1, -1)
        level = LEVELS[int(pred["pred"])]
        # exact Tree SHAP computed by XGBoost itself (pred_contribs): identical to shap.TreeExplainer,
        # but independent of the installed shap version
        sv = np.asarray(self.model.clf.get_booster().predict(xgb.DMatrix(X), pred_contribs=True))
        # multi-class: (n, classes, features + bias); last column is the bias term
        contrib = (sv[0, int(pred["pred"]), :-1] if sv.ndim == 3 else sv[0, :-1])
        order = np.argsort(-np.abs(contrib))[:4]
        shap_top = [dict(feature=NICE.get(self.model.features[i], self.model.features[i]),
                         value=round(float(X[0, i]), 2), contribution=round(float(contrib[i]), 3)) for i in order]
        vae_top = []
        if self.model.vae is not None:
            xv = X[0, self.model._vae_idx]
            vae_top = [NICE.get(n, n) for n, _ in self.model.vae.top_anomalous_features(xv, self.model.vae_features)]
        feats = {k: round(float(row[k]), 2) for k in EVIDENCE_FEATURES}
        feats["pct_over_limit"] = round(100 * float(row["frac_over_limit"]))
        traffic = None
        if has_video and not pd.isna(row.get("tc_car", np.nan)):
            traffic = dict(cars=round(float(row["tc_car"]), 1), motorcycles=round(float(row["tc_motorcycle"]), 1),
                           trucks=round(float(row["tc_truck"]), 1), buses=round(float(row["tc_bus"]), 1),
                           pedestrians=round(float(row["tc_person"]), 1))
        ev = dict(
            window_id=row.get("window_id", "upload"), road_type=row["road_type"], window_seconds=C.WINDOW_S,
            speed_limit_kmh=C.SPEED_LIMIT_KMH.get(row["road_type"], 50),
            risk_level=level,
            scores=dict(p_low=round(float(pred["p_normal"]), 2), p_medium=round(float(pred["p_aggressive"]), 2),
                        p_high=round(float(pred["p_risky"]), 2), anomaly=round(float(pred["anomaly"]), 2),
                        confidence=round(float(pred["confidence"]), 2)),
            features=feats, events=events, traffic=traffic,
            top_factors_shap=shap_top, unusual_features_vae=vae_top,
        )
        # retrieval uses the traffic dict with feature-style keys
        rag_ev = dict(features=dict(row[["frac_over_limit", "speed_std", "heading_change_deg"]].astype(float)),
                      events=events, road_type=row["road_type"],
                      traffic=None if traffic is None else {f"tc_{k}": float(row[f"tc_{k}"]) for k in
                                                            ["motorcycle", "truck", "bus", "person", "total_vehicles"]})
        hits, query = self.retriever.retrieve(rag_ev)
        # legal-consequence sentences are removed from what the LLM sees (it must not claim offences; G5)
        ev["rules"] = [dict(id=h["id"], title=h["title"], numbers=h["numbers"],
                            text=" ".join(x for x in re.split(r"(?<=\.)\s+", h["text"]) if not re.search(r"offence|penal|fine", x, re.I)))
                       for h in hits]
        ev["allowed_numbers"] = allowed_numbers(ev)
        ev["typed_numbers"] = typed_numbers(ev)
        ev["_rag_query"] = query
        return ev

    # ---------------------------------------------------------------- generation with guardrails
    def explain(self, ev: dict, provider=None) -> dict:
        provider = provider or self.provider
        trace, feedback, raw = [], None, None
        payload = {k: v for k, v in ev.items() if not k.startswith("_") and k not in ("allowed_numbers", "typed_numbers")}
        for attempt in range(1 + C.LLM_MAX_REPAIRS):
            t = time.time()
            try:
                raw = provider.generate(payload, feedback, raw)
                res = validate(raw, ev)
            except Exception as e:  # network / API errors are treated as a failed attempt
                raw, res = None, dict(passed=False, violations=[f"provider error: {e}"], output=None)
            trace.append(dict(attempt=attempt, provider=provider.name, passed=res["passed"],
                              violations=res["violations"], latency_s=round(time.time() - t, 2),
                              raw_output=(raw or "")[:1500]))
            _log(dict(window=ev.get("window_id"), provider=provider.name, attempt=attempt,
                      passed=res["passed"], violations=res["violations"], raw=raw))
            if res["passed"]:
                return dict(explanation=res["output"], source=provider.name, trace=trace)
            feedback = res["violations"]
        fb = TemplateGenerator().generate(payload)
        res = validate(fb, ev)
        trace.append(dict(attempt="fallback", provider="template", passed=res["passed"], violations=res["violations"]))
        return dict(explanation=res["output"], source="template_fallback", trace=trace)

    # ---------------------------------------------------------------- public API
    def assess_window(self, row: pd.Series, events: list, has_video=True, provider=None) -> dict:
        pred = self.model.predict(row.to_frame().T.astype({c: float for c in self.model.features}))
        pred = pred.iloc[0]
        reason = abstain_reason(dict(valid_frac=row.get("valid_frac", 1.0)), pred)
        report = dict(window_id=row.get("window_id", "upload"), road_type=row["road_type"],
                      probabilities=dict(low=float(pred.p_normal), medium=float(pred.p_aggressive), high=float(pred.p_risky)),
                      anomaly=float(pred.anomaly), fused_score=float(pred.fused_score), confidence=float(pred.confidence),
                      events=events, abstained=reason is not None, abstain_reason=reason)
        if reason:
            msg = {
                "insufficient_sensor_data": ("Too little sensor data in this window", "اس وقفے میں سینسر ڈیٹا ناکافی ہے"),
                "out_of_distribution_input": ("Sensor values are outside the range the model was trained on (possible sensor fault)",
                                              "سینسر کی قدریں تربیتی ڈیٹا کی حد سے باہر ہیں (ممکنہ سینسر خرابی)"),
                "low_confidence": ("The model is not confident enough to assign a risk level",
                                   "ماڈل خطرے کی سطح طے کرنے کے لیے کافی پُراعتماد نہیں"),
            }[reason]
            report.update(risk_level="needs_review",
                          explanation=dict(english=f"Assessment withheld: {msg[0]}. Please review this segment manually.",
                                           urdu=f"تشخیص روک دی گئی: {msg[1]}۔ براہ کرم اس حصے کا خود جائزہ لیں۔",
                                           cited_rules=[]),
                          source="abstention", trace=[], evidence=None)
            return report
        ev = self.build_evidence(row, events, pred, has_video)
        out = self.explain(ev, provider)
        report.update(risk_level=ev["risk_level"], evidence=ev, **out)
        return report

    def assess_upload(self, sensors: pd.DataFrame, counts: pd.DataFrame | None, provider=None):
        """Assess every window of an uploaded segment; returns (reports, windows_df)."""
        W, E = F.build_windows(sensors, counts)
        reports = [self.assess_window(r, E[r.window_id], has_video=counts is not None, provider=provider)
                   for _, r in W.iterrows()]
        return reports, W


def _log(rec):
    """Append every LLM attempt to results/llm_attempts.jsonl (for debugging and for the report)."""
    try:
        C.RESULTS_DIR.mkdir(exist_ok=True)
        with open(C.RESULTS_DIR / "llm_attempts.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


def dumps(report) -> str:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    return json.dumps(report, ensure_ascii=False, indent=1, default=conv)
