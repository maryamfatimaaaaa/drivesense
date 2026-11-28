"""Unit tests for the safety-critical parts: guardrails, retrieval filter, abstention."""
import json

import pandas as pd
import pytest

from drivesense import config as C
from drivesense.guardrails import validate
from drivesense.llm import FAULTS, FaultInjectingLLM, TemplateGenerator
from drivesense.pipeline import DriveSense
from drivesense.rag import RuleRetriever


@pytest.fixture(scope="module")
def setup():
    W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
    E = json.load(open(C.CACHE_DIR / "events.json"))
    ds = DriveSense()
    evs = []
    for i in range(0, 600, 40):
        r = W.iloc[i]
        p = ds.model.predict(r.to_frame().T.astype({c: float for c in ds.model.features})).iloc[0]
        evs.append(ds.build_evidence(r, E[r.window_id], p, True))
    return ds, evs


def test_clean_output_passes(setup):
    _, evs = setup
    for ev in evs:
        assert validate(TemplateGenerator().generate(ev), ev)["passed"]


@pytest.mark.parametrize("fault", FAULTS)
def test_every_fault_is_caught(setup, fault):
    _, evs = setup
    for ev in evs:
        raw = FaultInjectingLLM(fault=fault).generate(ev)
        if raw != TemplateGenerator().generate(ev):
            assert not validate(raw, ev)["passed"], fault


def test_unparseable_output_rejected(setup):
    _, evs = setup
    assert not validate("Sure! Here is the explanation: high risk", evs[0])["passed"]


def test_faulty_provider_never_reaches_user(setup):
    ds, evs = setup
    for ev in evs:
        out = ds.explain(ev, provider=FaultInjectingLLM(fault="near_miss"))
        assert out["source"] == "template_fallback"


def test_no_wrong_road_speed_rule():
    R = RuleRetriever()
    ev = dict(features=dict(frac_over_limit=0.9, speed_std=1, heading_change_deg=0), events=[], road_type="highway", traffic=None)
    ids = [h["id"] for h in R.retrieve(ev)[0]]
    assert "R01" in ids and "R03" not in ids


def test_abstention_on_bad_input(setup):
    ds, _ = setup
    W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
    E = json.load(open(C.CACHE_DIR / "events.json"))
    r = W.iloc[0].copy()
    r["valid_frac"] = 0.3
    assert ds.assess_window(r, E[r.window_id])["abstain_reason"] == "insufficient_sensor_data"
    r["valid_frac"], r["jerk_abs_max"] = 1.0, 900.0
    assert ds.assess_window(r, E[r.window_id])["abstain_reason"] == "out_of_distribution_input"


# ---------------------------------------------------------------- realistic LLM phrasing (regression for false rejections)
FIX = C.ROOT / "tests" / "fixtures"


def _answers():
    return json.load(open(FIX / "llm_style_answers.json", encoding="utf-8"))


@pytest.mark.parametrize("ans", _answers(), ids=lambda a: a["name"])
def test_realistic_correct_answers_pass(ans):
    ev = json.load(open(FIX / "evidence_risky.json", encoding="utf-8"))
    body = {k: v for k, v in ans.items() if k != "name"}
    assert validate(json.dumps(body, ensure_ascii=False), ev)["violations"] == []


def test_realistic_answer_with_fabrication_fails():
    ev = json.load(open(FIX / "evidence_risky.json", encoding="utf-8"))
    a = _answers()[0]
    a["english"] = a["english"].replace("42.4 km/h", "63.0 km/h")
    assert not validate(json.dumps(a, ensure_ascii=False), ev)["passed"]


def test_format_variants_are_normalised():
    ev = json.load(open(FIX / "evidence_risky.json", encoding="utf-8"))
    a = {k: v for k, v in _answers()[0].items() if k != "name"}
    a["risk_level"], a["cited_rules"] = "High risk", ["[R07]"]
    assert validate(json.dumps(a, ensure_ascii=False), ev)["passed"]
