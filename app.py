"""DriveSense PK - Gradio demo.

    python app.py                     # http://127.0.0.1:7860
    set GROQ_API_KEY=gsk_...          # (Windows)  enables the hosted Llama 3.3 writer
    export GEMINI_API_KEY=...         # (Mac/Linux) enables Gemini 2.5 Flash
"""
from __future__ import annotations

import html
import inspect
import json
import os

import cv2
import gradio as gr
import pandas as pd

from drivesense import config as C, vision as V
from drivesense.guardrails import validate
from drivesense.llm import FAULTS, FaultInjectingLLM
from drivesense.pipeline import DriveSense

SAMPLES = C.ROOT / "samples"
ENGINES = {r: DriveSense(C.MODELS_DIR / f"risk_model_{r}.pkl") for r in ("session", "rule")}
STATE = {"reports": [], "W": None, "provider": "template", "provider_error": None}
ORDER = ["risky_secondary", "aggressive_highway", "normal_secondary", "normal_highway", "corrupted"]
SAMPLE_INFO = {
    "risky_secondary": "Risky trip · secondary road · dense motorcycles",
    "aggressive_highway": "Aggressive trip · highway",
    "normal_secondary": "Normal trip · secondary road",
    "normal_highway": "Normal trip · highway",
    "corrupted": "Corrupted log · sensor dropout + impossible spike",
}
SAMPLE_NAMES = sorted({p.name.replace("_sensors.csv", "") for p in SAMPLES.glob("*_sensors.csv")},
                      key=lambda n: ORDER.index(n) if n in ORDER else 99)
SAMPLE_CHOICES = [(SAMPLE_INFO.get(n, n), n) for n in SAMPLE_NAMES]

LEVEL = {  # colour, label, Urdu label
    "low": ("#2E7D32", "LOW RISK", "کم خطرہ"),
    "medium": ("#B26A00", "MEDIUM RISK", "درمیانہ خطرہ"),
    "high": ("#C62828", "HIGH RISK", "زیادہ خطرہ"),
    "needs_review": ("#546E7A", "NEEDS HUMAN REVIEW", "انسانی جائزہ درکار"),
}
GUARDS = [("G1", "Valid JSON answer"), ("G2", "Risk level not changed"), ("G3", "Every number backed by evidence"),
          ("G4", "Only retrieved rules cited"), ("G5", "No crash / legal / fine claims"),
          ("G6", "No unobservable driver state"), ("G7", "Only detected events mentioned"),
          ("G8", "Correct language & script"), ("G9", "Length limits")]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@500;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
.gradio-container{max-width:1380px !important;font-family:Inter,Arial,sans-serif}
.ds-hero{background:linear-gradient(120deg,#14213D 0%,#1F3A68 100%);color:#F6F4EE;border-radius:18px;padding:26px 30px;display:flex;justify-content:space-between;align-items:center;gap:20px}
.ds-hero h1{font-family:'Space Grotesk',Arial;font-size:34px;margin:0;color:#F6F4EE}
.ds-hero p{margin:6px 0 0;color:#C9D2E3;font-size:15px}
.ds-pill{display:inline-block;padding:5px 12px;border-radius:999px;font-size:13px;font-weight:600;margin:3px 4px 3px 0}
.ds-card{background:var(--block-background-fill);border:1px solid var(--border-color-primary);border-radius:14px;padding:18px}
.ds-kpis{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.ds-kpi{border-radius:12px;padding:12px 14px;border:1px solid var(--border-color-primary);background:var(--block-background-fill)}
.ds-kpi b{display:block;font-family:'Space Grotesk',Arial;font-size:28px}
.ds-kpi span{font-size:13px;opacity:.75}
.ds-tl{display:flex;gap:4px;margin-top:4px}
.ds-tl div{flex:1;border-radius:8px;padding:8px 4px;text-align:center;color:#fff;font-size:12px;font-weight:600;line-height:1.3}
.ds-risk{border-radius:16px;padding:20px 24px;color:#fff !important;display:grid;grid-template-columns:300px 1fr;gap:28px;align-items:center}
.ds-risk *{color:#fff !important}
.ds-risk .lvl{font-family:'Space Grotesk',Arial;font-size:36px;font-weight:700;letter-spacing:.5px;line-height:1.1}
.ds-risk .ur{font-family:'Noto Nastaliq Urdu',serif;font-size:20px;line-height:2.2}
.ds-meters{display:grid;grid-template-columns:1fr 1fr;gap:4px 24px}
.ds-meter{background:rgba(255,255,255,.28);border-radius:6px;height:10px;margin:4px 0 8px}
.ds-meter i{display:block;height:10px;border-radius:6px;background:#fff}
.ds-small{font-size:14px}
.ds-expl{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.ds-en{font-size:16px;line-height:1.65}
.ds-urdu{direction:rtl;text-align:right;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq',serif;font-size:19px;line-height:2.25}
.ds-src{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.ds-why{font-size:13px;background:#FFF4E0;color:#6B3E00;border-radius:10px;padding:10px 12px;margin-top:8px}
.ds-bar{display:grid;grid-template-columns:210px 1fr 60px;align-items:center;gap:8px;margin:6px 0;font-size:14px}
.ds-bar .track{background:var(--border-color-primary);border-radius:6px;height:14px;position:relative}
.ds-bar .fill{position:absolute;top:0;height:14px;border-radius:6px}
.ds-table{width:100%;border-collapse:collapse;font-size:14px}
.ds-table th{text-align:left;padding:8px;border-bottom:2px solid var(--border-color-primary);opacity:.8}
.ds-table td{padding:8px;border-bottom:1px solid var(--border-color-primary)}
.ds-rule{border-left:4px solid #F2A541;padding:8px 12px;margin:8px 0;background:var(--background-fill-secondary);border-radius:0 10px 10px 0}
.ds-check{display:flex;gap:10px;align-items:center;padding:5px 0;font-size:14px}
.ds-empty{opacity:.6;padding:30px;text-align:center}
"""
THEME = gr.themes.Soft(primary_hue="amber", secondary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"])
_LAUNCH = inspect.signature(gr.Blocks.launch).parameters
BLOCKS_KW = {} if "css" in _LAUNCH else {"css": CSS, "theme": THEME}       # gradio 5 vs 6
LAUNCH_KW = {"css": CSS, "theme": THEME} if "css" in _LAUNCH else {}


def pill(text, bg, fg="#fff"):
    return f"<span class='ds-pill' style='background:{bg};color:{fg}'>{html.escape(text)}</span>"


# ------------------------------------------------------------------------------------------ data in
def _read_sensors(path, road):
    df = pd.read_csv(path)
    if "road_type" not in df or road != "from file":
        df["road_type"] = road if road != "from file" else "secondary"
    df["trip_id"], df["driver_id"], df["session_label"] = "upload", "unknown", "normal"
    keep = ["trip_id", "driver_id", "road_type", "session_label", "time_s", "speed_kmh", "accel_x", "accel_y",
            "accel_z", "gyro_x", "gyro_y", "gyro_z", "pitch", "lat", "lon"]
    missing = [k for k in keep if k not in df]
    if missing:
        raise gr.Error(f"Sensor CSV is missing columns: {missing}")
    num = keep[4:]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")   # strings never reach the model or the prompt
    return df[keep]


# ------------------------------------------------------------------------------------------ renderers
def kpis_html(reports):
    n = len(reports)
    c = {k: sum(r["risk_level"] == k for r in reports) for k in LEVEL}
    cells = [("Windows (10 s)", n, "#14213D")] + [(LEVEL[k][1].title(), c[k], LEVEL[k][0]) for k in ["high", "medium", "low", "needs_review"]]
    return "<div class='ds-kpis'>" + "".join(
        f"<div class='ds-kpi' style='border-top:4px solid {col}'><b style='color:{col}'>{v}</b><span>{lab}</span></div>"
        for lab, v, col in cells) + "</div>"


def timeline_html(reports, W):
    blocks = []
    for i, r in enumerate(reports):
        col, lab, _ = LEVEL[r["risk_level"]]
        t0 = int(W.t_start.iat[i])
        blocks.append(f"<div style='background:{col}' title='{lab}'>W{i + 1}<br>{t0}–{t0 + 10}s<br>{lab.replace(' RISK', '').replace('NEEDS HUMAN ', '')}</div>")
    return "<div class='ds-card'><div style='font-weight:600;margin-bottom:6px'>Timeline of the drive</div><div class='ds-tl'>" + "".join(blocks) + "</div></div>"


def risk_html(r):
    col, lab, ur = LEVEL[r["risk_level"]]
    if r["abstained"]:
        why = r["abstain_reason"].replace("_", " ")
        return (f"<div class='ds-risk' style='background:{col}'><div><div class='lvl'>{lab}</div><div class='ur'>{ur}</div></div>"
                f"<div class='ds-small'>Reason: <b>{why}</b>.<br>No risk level is given and the LLM is not called. "
                f"A person should look at the raw data for this window.</div></div>")
    p = r["probabilities"]
    meters = "".join(f"<div class='ds-small'>{k} {v:.0%}</div><div class='ds-meter'><i style='width:{v * 100:.0f}%'></i></div>"
                     for k, v in [("Classifier: low", p["low"]), ("Classifier: medium", p["medium"]), ("Classifier: high", p["high"]),
                                  ("VAE anomaly (vs normal driving)", r["anomaly"])])
    top = max(p, key=p.get)
    note = "" if top == {"low": "low", "medium": "medium", "high": "high"}[r["risk_level"]] else \
        f"<div class='ds-small' style='margin-top:4px'>Raised from the classifier’s ‘{top}’ by the VAE anomaly score (fusion).</div>"
    return (f"<div class='ds-risk' style='background:{col}'><div><div class='lvl'>{lab}</div><div class='ur'>{ur}</div>"
            f"<div class='ds-small'>fused score {r['fused_score']:.2f} · confidence {r['confidence']:.0%}</div></div>"
            f"<div><div class='ds-meters'>{meters}</div>{note}</div></div>")


def source_badge(r):
    src, prov = r["source"], STATE["provider"]
    name = {"groq": "Groq · Llama 3.3 70B", "gemini": "Gemini 2.5 Flash", "template": "Offline writer (no LLM)"}
    if src == "abstention":
        return pill("Fixed abstention message", "#546E7A")
    if src == "template_fallback":
        llm_attempts = [t for t in r["trace"] if t["attempt"] != "fallback"]
        reasons = sorted({v for t in llm_attempts for v in t["violations"]})
        items = "".join(f"<li>{html.escape(x)}</li>" for x in reasons[:6])
        return (pill("Safe fallback text", "#B26A00") + pill(f"{name.get(llm_attempts[0]['provider'], 'LLM')} answer rejected", "#C62828")
                + f"<div class='ds-why'><b>Why the LLM answer was not shown</b> ({len(llm_attempts)} attempt(s)):<ul style='margin:4px 0 0 18px'>{items}</ul>"
                  "See the <i>Safety checks</i> tab for the raw LLM output.</div>")
    tries = len([t for t in r["trace"] if t["attempt"] != "fallback"])
    extra = " after 1 repair" if tries > 1 else ""
    return pill(f"Written by {name.get(src, src)}", "#14213D") + pill(f"✓ Passed all 9 checks{extra}", "#2E7D32")


def expl_html(r):
    e = r["explanation"]
    return (f"<div class='ds-src'>{source_badge(r)}</div><div class='ds-expl'>"
            f"<div class='ds-card'><div style='font-weight:600;margin-bottom:6px'>English</div><div class='ds-en'>{html.escape(e['english'])}</div></div>"
            f"<div class='ds-card'><div style='font-weight:600;margin-bottom:6px;text-align:right'>اردو</div><div class='ds-urdu'>{html.escape(e['urdu'])}</div></div></div>")


def events_html(r):
    ev = r.get("evidence")
    rows = "".join(f"<tr><td>{e['type'].replace('_', ' ')}</td><td>{e['t_start']}–{e['t_end']} s</td><td>{e['peak']} {e['unit']}</td><td>{e['speed_kmh']} km/h</td></tr>"
                   for e in r["events"]) or "<tr><td colspan=4>No hard braking, sudden acceleration or swerving detected.</td></tr>"
    out = f"<table class='ds-table'><tr><th>Event</th><th>When (in window)</th><th>Peak</th><th>Speed</th></tr>{rows}</table>"
    if ev and ev["traffic"]:
        chips = "".join(pill(f"{k} {v}/frame", "#ECE8DD", "#14213D") for k, v in ev["traffic"].items())
        out += f"<div style='margin-top:14px'><b>Road camera (YOLOv8n, mean per frame)</b><br>{chips}</div>"
    elif ev:
        out += "<div style='margin-top:14px;opacity:.7'>No video: traffic context not available.</div>"
    if ev and ev.get("unusual_features_vae"):
        out += "<div style='margin-top:10px'><b>Most unusual vs normal driving (VAE):</b> " + ", ".join(ev["unusual_features_vae"]) + "</div>"
    return out


def shap_html(r):
    ev = r.get("evidence")
    if not ev:
        return "<div class='ds-empty'>Withheld window: no model explanation.</div>"
    sh = ev["top_factors_shap"]
    m = max(abs(s["contribution"]) for s in sh) or 1
    bars = ""
    for s in sh:
        w = abs(s["contribution"]) / m * 50
        col = "#C62828" if s["contribution"] > 0 else "#2E6F95"
        left = 50 if s["contribution"] > 0 else 50 - w
        bars += (f"<div class='ds-bar'><div>{html.escape(s['feature'])} <span style='opacity:.6'>= {s['value']}</span></div>"
                 f"<div class='track'><div style='position:absolute;left:50%;top:-3px;width:1px;height:20px;background:#888'></div>"
                 f"<div class='fill' style='left:{left}%;width:{w}%;background:{col}'></div></div><div>{s['contribution']:+.2f}</div></div>")
    return (f"<div style='margin-bottom:8px'>Features that pushed this window <span style='color:#C62828'><b>towards</b></span> or "
            f"<span style='color:#2E6F95'><b>away from</b></span> ‘{r['risk_level']}’ (SHAP, from XGBoost)</div>{bars}")


def rules_html(r):
    ev = r.get("evidence")
    if not ev:
        return "<div class='ds-empty'>No rules retrieved for a withheld window.</div>"
    cited = set(r["explanation"].get("cited_rules") or [])
    out = f"<div style='opacity:.75;font-size:13px'>Retrieved with BM25 + road-type filter. Query: <i>{html.escape(ev['_rag_query'])}</i></div>"
    for x in ev["rules"]:
        tag = pill("cited", "#2E7D32") if x["id"] in cited else ""
        out += f"<div class='ds-rule'><b>[{x['id']}] {html.escape(x['title'])}</b> {tag}<br>{html.escape(x['text'])}</div>"
    return out


def checks_html(r):
    if r["source"] == "abstention":
        return "<div class='ds-empty'>Withheld window: no text was generated, so nothing to check.</div>"
    out = ""
    for t in r["trace"]:
        failed = {v.split(" ")[0] for v in t["violations"]}
        title = "Fallback text" if t["attempt"] == "fallback" else f"Attempt {t['attempt'] + 1} · {t['provider']}"
        st = pill("PASSED", "#2E7D32") if t["passed"] else pill("REJECTED", "#C62828")
        rows = "".join(f"<div class='ds-check'>{'❌' if g in failed else '✅'} <b>{g}</b> {d}</div>" for g, d in GUARDS)
        errs = "".join(f"<div style='color:#C62828;font-size:13px'>• {html.escape(v)}</div>" for v in t["violations"])
        raw = ""
        if t.get("raw_output") and t["provider"] not in ("template",):
            raw = f"<details style='margin-top:6px'><summary>Raw LLM output</summary><pre style='white-space:pre-wrap;font-size:12px'>{html.escape(t['raw_output'])}</pre></details>"
        out += f"<div class='ds-card' style='margin-bottom:10px'><b>{title}</b> {st}<div style='margin-top:6px'>{rows}</div>{errs}{raw}</div>"
    return out


EMPTY = ("<div class='ds-empty'>Choose a sample (or upload a log) and press <b>Assess drive</b>.</div>",) + ("",) * 5


def show(i):
    if not STATE["reports"]:
        return EMPTY
    r = STATE["reports"][int(i)]
    return risk_html(r), expl_html(r), events_html(r), shap_html(r), rules_html(r), checks_html(r)


def status_html(provider, err=None):
    names = {"template": "Offline writer", "groq": "Groq · Llama 3.3", "gemini": "Gemini 2.5 Flash"}
    if err:
        return pill(f"{names[provider]} unavailable → offline writer", "#C62828") + f"<div class='ds-why'>{html.escape(err)}</div>"
    key_ok = provider == "template" or bool(os.environ.get("GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"))
    return pill(f"Writer: {names[provider]}", "#14213D") + (pill("API key found", "#2E7D32") if provider != "template" and key_ok else "")


# ------------------------------------------------------------------------------------------ actions
def run(sample, sensor_file, video_file, road, regime, provider, api_key):
    if api_key and api_key.strip():
        os.environ["GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"] = api_key.strip()
    ds = ENGINES[regime]
    ds.set_provider(provider)
    STATE.update(provider=provider, provider_error=ds.provider_error)
    if sensor_file is not None:
        sensors = _read_sensors(sensor_file, road)
    elif sample:
        sensors = _read_sensors(SAMPLES / f"{sample}_sensors.csv", "from file")
    else:
        raise gr.Error("Choose a sample or upload a sensor CSV")
    counts = None
    if video_file is not None:
        counts = V.count_video(video_file, trip_id="upload")
    elif sample and sensor_file is None and (SAMPLES / f"{sample}_traffic.csv").exists():
        counts = pd.read_csv(SAMPLES / f"{sample}_traffic.csv").assign(trip_id="upload")
    reports, W = ds.assess_upload(sensors, counts)
    STATE.update(reports=reports, W=W)
    worst = max(range(len(reports)), key=lambda i: ({"high": 3, "medium": 2, "low": 1}.get(reports[i]["risk_level"], 0), reports[i]["fused_score"]))
    short = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "needs_review": "REVIEW"}
    choices = [(f"W{i + 1} · {int(W.t_start.iat[i])}–{int(W.t_start.iat[i]) + 10}s · {short[r['risk_level']]}", i)
               for i, r in enumerate(reports)]
    return (kpis_html(reports), timeline_html(reports, W), gr.update(choices=choices, value=worst),
            status_html(provider, ds.provider_error)) + show(worst)


def playground(i, fault):
    if not STATE["reports"]:
        raise gr.Error("Assess a drive first (tab 1)")
    i = max(0, min(int(i) - 1, len(STATE["reports"]) - 1))
    r = STATE["reports"][i]
    ev = r.get("evidence")
    if not ev:
        raise gr.Error("That window was withheld (abstention). Pick another window number.")
    payload = {k: v for k, v in ev.items() if not k.startswith("_") and k not in ("allowed_numbers", "typed_numbers")}
    raw = FaultInjectingLLM(fault=fault).generate(payload)
    res = validate(raw, ev)
    shown = ENGINES["session"].explain(ev, provider=FaultInjectingLLM(fault=fault))
    viol = "".join(f"<div style='color:#C62828'>❌ {html.escape(v)}</div>" for v in res["violations"]) or "<div>✅ no violation found</div>"
    left = f"<div class='ds-card'><b>Faulty LLM output</b> {pill(fault.replace('_', ' '), '#C62828')}<div class='ds-en' style='margin-top:8px'>{html.escape(json.loads(raw)['english'])}</div></div>"
    mid = f"<div class='ds-card'><b>Fact-checker verdict</b><div style='margin-top:8px'>{viol}</div></div>"
    right = (f"<div class='ds-card'><b>What the user sees</b> {pill(shown['source'].replace('_', ' '), '#2E7D32')}"
             f"<div class='ds-en' style='margin-top:8px'>{html.escape(shown['explanation']['english'])}</div></div>")
    return left, mid, right


def detect(img):
    if img is None:
        img = cv2.cvtColor(cv2.imread(str(C.ROOT / "assets" / "bus.jpg")), cv2.COLOR_BGR2RGB)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    counts, boxes = V.count_frame(bgr)
    chips = "".join(pill(f"{k}: {v}", "#ECE8DD", "#14213D") for k, v in counts.items())
    return cv2.cvtColor(V.annotate(bgr, boxes), cv2.COLOR_BGR2RGB), f"<div class='ds-card'><b>Counts</b><br>{chips}</div>"


# ------------------------------------------------------------------------------------------ layout
HERO = """<div class='ds-hero'><div><h1>🚗 DriveSense PK</h1>
<p>Explainable driving-risk assessment for Pakistani roads · every 10 seconds · English + اردو</p></div>
<div style='text-align:right'><span class='ds-pill' style='background:#F2A541;color:#14213D'>Advisory only — not an enforcement decision</span><br>
<span class='ds-pill' style='background:#1E2D4F;color:#C9D2E3'>XGBoost + VAE · YOLOv8n · RAG · guarded LLM</span></div></div>"""

with gr.Blocks(title="DriveSense PK", **BLOCKS_KW) as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("🛣️ Assess a drive"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=320):
                    with gr.Group():
                        sample = gr.Dropdown(SAMPLE_CHOICES, value=SAMPLE_NAMES[0] if SAMPLE_NAMES else None, label="Sample drive (60 s)")
                        sensor_file = gr.File(label="…or upload your own sensor CSV", file_types=[".csv"], type="filepath", height=130)
                        video_file = gr.Video(label="Optional road-facing video (mp4)", height=190)
                    with gr.Group():
                        provider = gr.Radio([("Offline writer", "template"), ("Groq · Llama 3.3", "groq"), ("Gemini Flash", "gemini")],
                                            value="groq" if os.environ.get("GROQ_API_KEY") else "template", label="Explanation writer")
                        key = gr.Textbox(label="API key (only if not set in the terminal; never stored)", type="password", placeholder="gsk_… or AIza…")
                    with gr.Accordion("Advanced", open=False):
                        road = gr.Dropdown(["from file", "secondary", "highway"], value="from file", label="Road type for uploads")
                        regime = gr.Radio([("Session labels (recommended)", "session"), ("Rule labels", "rule")], value="session", label="Model")
                    go = gr.Button("Assess drive", variant="primary", size="lg")
                    status = gr.HTML(status_html("groq" if os.environ.get("GROQ_API_KEY") else "template"))
                with gr.Column(scale=3):
                    kpis = gr.HTML()
                    timeline = gr.HTML()
                    pick = gr.Radio(label="Open a window", choices=[], interactive=True)
                    risk = gr.HTML(EMPTY[0])
                    expl = gr.HTML()
                    with gr.Tabs():
                        with gr.Tab("Evidence"):
                            events = gr.HTML()
                        with gr.Tab("Why this level (SHAP)"):
                            shapv = gr.HTML()
                        with gr.Tab("Traffic rules (RAG)"):
                            rules = gr.HTML()
                        with gr.Tab("Safety checks"):
                            checks = gr.HTML()
            outs = [risk, expl, events, shapv, rules, checks]
            go.click(run, [sample, sensor_file, video_file, road, regime, provider, key], [kpis, timeline, pick, status] + outs)
            pick.change(show, pick, outs)
        with gr.Tab("🛡️ When the AI is wrong"):
            gr.Markdown("Inject a known hallucination into the LLM's answer and watch the fact-checker catch it. "
                        "The user only ever sees verified text: one repair attempt, then a safe fallback.")
            with gr.Row():
                gwin = gr.Number(value=1, label="Window number (W1 = 1)", precision=0)
                fault = gr.Dropdown([(f.replace("_", " "), f) for f in FAULTS], value="number_fabrication", label="Hallucination to inject")
                gbtn = gr.Button("Inject & check", variant="primary")
            with gr.Row(equal_height=True):
                g1, g2, g3 = gr.HTML(), gr.HTML(), gr.HTML()
            gbtn.click(playground, [gwin, fault], [g1, g2, g3])
        with gr.Tab("📷 Traffic context (YOLOv8n)"):
            with gr.Row():
                img_in = gr.Image(label="Road image (leave empty for a sample)", type="numpy")
                img_out = gr.Image(label="Detections")
            cnt = gr.HTML()
            gr.Button("Detect road users", variant="primary").click(detect, img_in, [img_out, cnt])
        with gr.Tab("ℹ️ About"):
            gr.Markdown(open(C.ROOT / "docs" / "00_overview.md", encoding="utf-8").read()
                        if (C.ROOT / "docs" / "00_overview.md").exists() else "")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), **LAUNCH_KW)
