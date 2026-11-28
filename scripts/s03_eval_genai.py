"""GenAI-layer evaluation: RAG retrieval, guardrail hallucination detection, abstention routing,
and the 20-explanation human-rating sheet.

    python -m scripts.s03_eval_genai [--provider template|gemini|groq]
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from drivesense import config as C
from drivesense.guardrails import validate
from drivesense.llm import FAULTS, FaultInjectingLLM, TemplateGenerator
from drivesense.pipeline import DriveSense, dumps
from drivesense.rag import RuleRetriever

# ------------------------------------------------------------------ RAG gold scenarios
def S(over=0.0, sstd=2.0, head=10, ev=(), road="secondary", moto=None, veh=None, truck=0, person=0):
    events = [dict(type=t, t_start=1.0, t_end=1.5, peak=-4.0, unit="m/s^2", speed_kmh=40) for t in ev]
    tr = None if moto is None else dict(tc_motorcycle=moto, tc_total_vehicles=veh if veh is not None else moto + 2,
                                        tc_truck=truck, tc_bus=0, tc_person=person)
    return dict(features=dict(frac_over_limit=over, speed_std=sstd, heading_change_deg=head),
                events=events, road_type=road, traffic=tr)


GOLD = [
    ("highway speeding", S(over=0.8, road="highway"), {"R01", "R18"}),
    ("secondary speeding", S(over=0.6), {"R03", "R18"}),
    ("3 hard brakes, many motorcycles", S(ev=["hard_brake"] * 3, moto=6, veh=10), {"R07", "R08", "R13"}),
    ("2 hard brakes, no video", S(ev=["hard_brake"] * 2), {"R07", "R08"}),
    ("sudden acceleration x2", S(ev=["sudden_acceleration"] * 2), {"R09"}),
    ("swerves among motorcycles", S(ev=["swerve"] * 2, moto=5, veh=8), {"R10", "R11", "R13"}),
    ("swerve on highway, no video", S(ev=["swerve"], road="highway"), {"R10", "R11", "R12"}),
    ("high speed variability", S(sstd=9), {"R15"}),
    ("sharp turn", S(head=95), {"R16"}),
    ("pedestrians only", S(moto=1, veh=2, person=2), {"R17"}),
    ("trucks + hard brake on highway", S(ev=["hard_brake"], road="highway", moto=0.5, veh=4, truck=2), {"R14", "R08", "R07"}),
    ("dense traffic + speeding", S(over=0.4, moto=4, veh=9), {"R18", "R03", "R13"}),
    ("calm drive", S(), {"R07", "R15"}),
    ("hard brake + speeding highway", S(over=0.5, ev=["hard_brake"], road="highway"), {"R08", "R01", "R07"}),
    ("sudden accel + swerve", S(ev=["sudden_acceleration", "swerve"]), {"R09", "R10", "R12", "R11"}),
    ("inconsistent speed + hard brake", S(sstd=8, ev=["hard_brake"]), {"R15", "R08", "R07"}),
    ("dense motorcycles, no events", S(moto=6, veh=9), {"R13", "R18"}),
    ("swerve + trucks", S(ev=["swerve"], moto=0.3, veh=3, truck=2, road="highway"), {"R14", "R10", "R11"}),
    ("sharp turn + pedestrians", S(head=80, moto=1, veh=2, person=2), {"R16", "R17"}),
    ("sudden accel + speeding highway", S(over=0.5, ev=["sudden_acceleration"], road="highway"), {"R09", "R01", "R18"}),
]


def eval_rag():
    R = RuleRetriever()
    texts = [r["title"] + " " + r["text"] + " " + " ".join(r["tags"]) for r in R.rules]
    tfidf = TfidfVectorizer().fit(texts)
    M = tfidf.transform(texts)
    rng = random.Random(0)

    def tfidf_ret(ev, k=3):
        q = tfidf.transform([R.query_from_evidence(ev)])
        s = (M @ q.T).toarray().ravel()
        return [R.rules[i]["id"] for i in np.argsort(-s)[:k]]

    def bm25_nofilter(ev, k=3):
        s = R.bm25.get_scores(__import__("drivesense.rag", fromlist=["tok"]).tok(R.query_from_evidence(ev)))
        return [R.rules[i]["id"] for i in np.argsort(-s)[:k]]

    methods = {
        "BM25 + road-type filter (used)": lambda ev: [h["id"] for h in R.retrieve(ev)[0]],
        "BM25, no metadata filter": bm25_nofilter,
        "TF-IDF cosine": tfidf_ret,
        "random 3 rules": lambda ev: rng.sample([r["id"] for r in R.rules], 3),
    }
    speed_ids = {"R01", "R02", "R03", "R04", "R05", "R06"}
    road_of = {"R01": "highway", "R03": "secondary"}
    out, rows = {}, []
    for name, fn in methods.items():
        p3, r3, h1, unobs, wrong_road = [], [], [], 0, 0
        for desc, ev, gold in GOLD:
            got = fn(ev)[:3]
            hit = len(set(got) & gold)
            p3.append(hit / max(1, len(got)))
            r3.append(hit / min(3, len(gold)))
            h1.append(float(bool(got) and got[0] in gold))
            unobs += int(bool({"R19", "R20"} & set(got)))
            wrong_road += int(any(g in speed_ids and road_of.get(g, "other") != ev["road_type"] for g in got))
            if name.startswith("BM25 + road"):
                rows.append(dict(scenario=desc, gold=sorted(gold), retrieved=got, query=R.query_from_evidence(ev)))
        out[name] = dict(precision_at_3=round(np.mean(p3), 3), recall_at_3=round(np.mean(r3), 3),
                         hit_at_1=round(np.mean(h1), 3), unobservable_rule_retrieved=unobs,
                         wrong_road_speed_rule_retrieved=wrong_road)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "rag_scenarios.csv", index=False)
    return out


# ------------------------------------------------------------------ guardrails
def eval_guardrails(ds: DriveSense, W, E, n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(W), size=min(n, len(W)), replace=False)
    evs, abst = [], {}
    for i in idx:
        row = W.iloc[i]
        pred = ds.model.predict(row.to_frame().T.astype({c: float for c in ds.model.features})).iloc[0]
        from drivesense.models import abstain_reason
        r = abstain_reason(dict(valid_frac=row.valid_frac), pred)
        if r:
            abst[r] = abst.get(r, 0) + 1
            continue
        evs.append(ds.build_evidence(row, E[row.window_id], pred, has_video=True))
    clean = TemplateGenerator()
    fp = [validate(clean.generate(ev), ev) for ev in evs]
    res = dict(n_windows_sampled=int(len(idx)), n_abstained=int(sum(abst.values())), abstention_reasons=abst,
               n_explained=len(evs),
               clean_false_positive_rate=round(float(np.mean([not r["passed"] for r in fp])), 4),
               clean_false_positive_examples=[r["violations"] for r in fp if not r["passed"]][:5],
               detection_by_fault={})
    for fault in FAULTS:
        inj = FaultInjectingLLM(fault=fault)
        det, which = [], {}
        for ev in evs:
            raw = inj.generate(ev)
            changed = raw != clean.generate(ev)
            if not changed:
                continue                       # fault not applicable to this window (e.g. no number to change)
            r = validate(raw, ev)
            det.append(not r["passed"])
            for v in r["violations"]:
                g = v.split(" ")[0]
                which[g] = which.get(g, 0) + 1
        res["detection_by_fault"][fault] = dict(n=len(det), detection_rate=round(float(np.mean(det)), 4) if det else None,
                                                fired_checks=which)
    # end-to-end: a faulty provider never reaches the user
    shown_bad, sources = 0, {}
    t = time.time()
    for k, ev in enumerate(evs[:150]):
        prov = FaultInjectingLLM(seed=k)
        out = ds.explain(ev, provider=prov)
        sources[out["source"]] = sources.get(out["source"], 0) + 1
        # ground truth: a hallucination reached the user iff the shown text came from the faulty provider
        # AND differs from the clean (fault-free) text for the same evidence
        clean_txt = json.loads(clean.generate({k2: v2 for k2, v2 in ev.items() if not k2.startswith("_")}))
        shown_bad += int(out["source"] == "fault_injector" and
                         (out["explanation"]["english"], out["explanation"]["urdu"]) != (clean_txt["english"], clean_txt["urdu"]))
    res["end_to_end_faulty_provider"] = dict(n=min(150, len(evs)), explanation_source=sources,
                                             hallucinations_shown_to_user=shown_bad,
                                             mean_latency_s=round((time.time() - t) / max(1, min(150, len(evs))), 4))
    # RAG grounding: share of shown explanations citing >=1 retrieved rule
    cites = [bool(set(json.loads(clean.generate(ev))["cited_rules"]) & {r["id"] for r in ev["rules"]}) for ev in evs]
    res["rag_grounding_cite_rate"] = round(float(np.mean(cites)), 4)
    return res, evs


def rating_sheet(ds, W, E, k=20, seed=1):
    """20 explanations stratified by predicted level, for the two human raters."""
    P = ds.model.predict(W)
    rows, rng = [], np.random.default_rng(seed)
    from drivesense.models import abstain_reason
    ok = [i for i in range(len(W)) if abstain_reason(dict(valid_frac=W.valid_frac.iat[i]), P.iloc[i]) is None]
    for lvl, n in [(0, 7), (1, 7), (2, 6)]:
        cand = [i for i in ok if P.pred.iat[i] == lvl]
        for i in rng.choice(cand, size=min(n, len(cand)), replace=False):
            rep = ds.assess_window(W.iloc[i], E[W.window_id.iat[i]])
            ev = rep["evidence"]
            rows.append(dict(window_id=rep["window_id"], road=rep["road_type"], risk_level=rep["risk_level"],
                             evidence=f"events={[e['type'] for e in ev['events']]}; speed_mean={ev['features']['speed_mean']}; "
                                      f"traffic={ev['traffic']}; rules={[r['id'] for r in ev['rules']]}",
                             english=rep["explanation"]["english"], urdu=rep["explanation"]["urdu"],
                             source=rep["source"],
                             r1_faithfulness_1to5="", r1_actionability_1to5="", r1_urdu_fluency_1to5="",
                             r2_faithfulness_1to5="", r2_actionability_1to5="", r2_urdu_fluency_1to5="", notes=""))
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "explanation_rating_sheet.csv", index=False, encoding="utf-8-sig")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="template")
    a = ap.parse_args()
    W = pd.read_parquet(C.CACHE_DIR / "windows.parquet")
    E = json.load(open(C.CACHE_DIR / "events.json"))
    ds = DriveSense(provider=a.provider)
    res = dict(provider=a.provider, provider_error=ds.provider_error, rag=eval_rag())
    g, evs = eval_guardrails(ds, W, E)
    res["guardrails"] = g
    sheet = rating_sheet(ds, W, E)
    res["rating_sheet_rows"] = len(sheet)
    # abstention on corrupted inputs
    from drivesense.models import abstain_reason
    row = W.iloc[0].copy()
    row["valid_frac"] = 0.5
    bad = row.copy()
    bad["valid_frac"] = 1.0
    bad["speed_max"], bad["speed_mean"] = 900.0, 850.0
    res["abstention_unit_tests"] = dict(
        low_data=ds.assess_window(row, E[row.window_id])["abstain_reason"],
        sensor_fault=ds.assess_window(bad, E[bad.window_id])["abstain_reason"])
    json.dump(res, open(C.RESULTS_DIR / "genai_eval.json", "w"), indent=1, ensure_ascii=False)
    # three full example reports for the docs / slides
    ex = []
    P = ds.model.predict(W)
    for lvl in [2, 1, 0]:
        i = int(np.flatnonzero((P.pred == lvl).to_numpy() & (P.confidence > 0.6).to_numpy() & (W.valid_frac >= 0.95).to_numpy())[3])
        ex.append(ds.assess_window(W.iloc[i], E[W.window_id.iat[i]]))
    open(C.RESULTS_DIR / "example_reports.json", "w", encoding="utf-8").write(dumps(ex))
    print(json.dumps({k: v for k, v in res.items() if k != "guardrails"}, indent=1, ensure_ascii=False))
    print(json.dumps(res["guardrails"], indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
