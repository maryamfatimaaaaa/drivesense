"""DriveSense - Gradio demo.

    python app.py                  # http://127.0.0.1:7860
    GROQ_API_KEY=... python app.py # enables the hosted Llama 3 provider (also GEMINI_API_KEY)
"""
from __future__ import annotations

import json
import os

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from drivesense import config as C, vision as V
from drivesense.guardrails import validate
from drivesense.llm import FAULTS, FaultInjectingLLM
from drivesense.pipeline import DriveSense

SAMPLES = C.ROOT / "samples"
ENGINES = {r: DriveSense(C.MODELS_DIR / f"risk_model_{r}.pkl") for r in ("session", "rule")}
STATE = {"reports": [], "W": None}
COLOR = {"low": "#2E7D32", "medium": "#E69500", "high": "#C62828", "needs_review": "#546E7A"}
ORDER = ["risky_secondary", "aggressive_highway", "normal_secondary", "normal_highway", "corrupted"]
SAMPLE_NAMES = sorted({p.name.replace("_sensors.csv", "") for p in SAMPLES.glob("*_sensors.csv")},
                      key=lambda n: ORDER.index(n) if n in ORDER else 99)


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
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")    # strings never reach the model or the prompt
    return df[keep]


def run(sample, sensor_file, video_file, road, regime, provider, api_key):
    if api_key:
        os.environ["GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"] = api_key.strip()
    ds = ENGINES[regime]
    ds.set_provider(provider)
    if sensor_file is not None:
        sensors = _read_sensors(sensor_file, road)
    elif sample:
        sensors = _read_sensors(SAMPLES / f"{sample}_sensors.csv", "from file")
    else:
        raise gr.Error("Choose a sample or upload a sensor CSV")
    counts = None
    if video_file is not None:
        counts = V.count_video(video_file, trip_id="upload")
    elif sample and (SAMPLES / f"{sample}_traffic.csv").exists() and sensor_file is None:
        counts = pd.read_csv(SAMPLES / f"{sample}_traffic.csv").assign(trip_id="upload")
    reports, W = ds.assess_upload(sensors, counts)
    STATE.update(reports=reports, W=W)
    table = pd.DataFrame([dict(window=i, start_s=int(W.t_start.iat[i]), risk=r["risk_level"],
                               confidence=round(r["confidence"], 2), anomaly=round(r["anomaly"], 2),
                               events=len(r["events"]), explanation=r["source"]) for i, r in enumerate(reports)])
    worst = max(range(len(reports)), key=lambda i: (reports[i]["risk_level"] == "high", reports[i]["fused_score"]))
    note = "" if ds.provider_error is None else f"⚠️ {provider} unavailable ({ds.provider_error}); using offline writer."
    return (table, gr.update(choices=list(range(len(reports))), value=worst), note) + show(worst)


def _badge(r):
    lvl = r["risk_level"]
    txt = {"needs_review": "NEEDS HUMAN REVIEW"}.get(lvl, f"{lvl.upper()} RISK")
    extra = f" — {r['abstain_reason'].replace('_', ' ')}" if r["abstained"] else ""
    if not r["abstained"]:
        top = max(r["probabilities"], key=r["probabilities"].get)
        extra = (f"<br>decision = classifier + VAE anomaly fusion · fused score {r['fused_score']:.2f} · "
                 f"anomaly {r['anomaly']:.2f} · classifier top class '{top}'")
    return (f"<div style='padding:14px;border-radius:10px;background:{COLOR[lvl]};color:white;font-size:22px;"
            f"font-weight:700'>{txt}<span style='font-size:14px;font-weight:400'>{extra}</span></div>")


def show(i):
    if not STATE["reports"]:
        return ("", None, None, "", "", "", "", {})
    r = STATE["reports"][int(i)]
    probs = {k: round(v, 3) for k, v in r["probabilities"].items()}
    fig = None
    ev = r.get("evidence")
    if ev:
        sh = pd.DataFrame(ev["top_factors_shap"])
        fig, ax = plt.subplots(figsize=(5, 2.4))
        ax.barh(sh.feature[::-1], sh.contribution[::-1], color=["#C62828" if c > 0 else "#2E6F95" for c in sh.contribution[::-1]])
        ax.set_title(f"SHAP: why '{r['risk_level']}' (+ pushes toward it)", fontsize=9)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
    events = "\n".join(f"• {e['type'].replace('_', ' ')} at {e['t_start']}–{e['t_end']} s, peak {e['peak']} {e['unit']}, "
                       f"{e['speed_kmh']} km/h" for e in r["events"]) or "No threshold events detected."
    if ev and ev["traffic"]:
        events += "\n\nVideo (YOLOv8n, mean per frame): " + ", ".join(f"{k} {v}" for k, v in ev["traffic"].items())
    rules = "\n\n".join(f"**[{x['id']}] {x['title']}** — {x['text']}" for x in (ev or {}).get("rules", [])) or "—"
    expl = r["explanation"]
    ur = f"<div dir='rtl' style='font-size:18px;line-height:1.9;font-family:\"Noto Nastaliq Urdu\",\"Jameel Noori Nastaleeq\",serif'>{expl['urdu']}</div>"
    trace = dict(source=r["source"], attempts=r["trace"], anomaly_score=round(r["anomaly"], 3),
                 fused_score=round(r["fused_score"], 3),
                 vae_unusual_features=(ev or {}).get("unusual_features_vae"), rag_query=(ev or {}).get("_rag_query"))
    return (_badge(r), probs, fig, events, rules, expl["english"], ur, trace)


def playground(i, fault):
    if not STATE["reports"]:
        raise gr.Error("Run an assessment first")
    r = STATE["reports"][int(i)]
    ev = r.get("evidence")
    if not ev:
        raise gr.Error("This window was withheld (abstention) - pick another window")
    raw = FaultInjectingLLM(fault=fault).generate({k: v for k, v in ev.items() if not k.startswith("_")})
    res = validate(raw, ev)
    shown = ENGINES["session"].explain(ev, provider=FaultInjectingLLM(fault=fault))
    return (json.loads(raw)["english"], "\n".join(res["violations"]) or "No violation found",
            shown["source"], shown["explanation"]["english"])


def detect(img):
    if img is None:
        img = cv2.cvtColor(cv2.imread(str(C.ROOT / "assets" / "bus.jpg")), cv2.COLOR_BGR2RGB)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    counts, boxes = V.count_frame(bgr)
    return cv2.cvtColor(V.annotate(bgr, boxes), cv2.COLOR_BGR2RGB), counts


with gr.Blocks(title="DriveSense PK") as demo:
    gr.Markdown("# DriveSense PK — explainable driving-risk assessment\n"
                "Sensor log (+ optional road-facing video) → risk level per 10 s window → evidence-grounded "
                "English/Urdu explanation. *Advisory only — not an enforcement decision.*")
    with gr.Tab("1 · Assess a segment"):
        with gr.Row():
            with gr.Column(scale=1):
                sample = gr.Dropdown(SAMPLE_NAMES, value=SAMPLE_NAMES[0] if SAMPLE_NAMES else None, label="Sample segment")
                sensor_file = gr.File(label="…or upload sensor CSV", file_types=[".csv"], type="filepath")
                video_file = gr.Video(label="Optional road-facing video (mp4)")
                road = gr.Dropdown(["from file", "secondary", "highway"], value="from file", label="Road type")
                regime = gr.Radio(["session", "rule"], value="session", label="Model trained on")
                provider = gr.Radio(["template", "groq", "gemini"], value="template", label="Explanation writer")
                key = gr.Textbox(label="API key (optional, not stored)", type="password")
                go = gr.Button("Assess", variant="primary")
                note = gr.Markdown()
            with gr.Column(scale=2):
                table = gr.Dataframe(label="Windows", interactive=False)
                pick = gr.Dropdown(label="Show window", choices=[])
                badge = gr.HTML()
                with gr.Row():
                    probs = gr.Label(label="Classifier probabilities")
                    shap_plot = gr.Plot(label="Top factors")
                events = gr.Textbox(label="Detected evidence", lines=5)
                en = gr.Textbox(label="Explanation (English)", lines=3)
                ur = gr.HTML(label="وضاحت (اردو)")
                rules = gr.Markdown(label="Retrieved rules")
                trace = gr.JSON(label="Guardrail trace & scores")
        outs = [badge, probs, shap_plot, events, rules, en, ur, trace]
        go.click(run, [sample, sensor_file, video_file, road, regime, provider, key], [table, pick, note] + outs)
        pick.change(show, pick, outs)
    with gr.Tab("2 · When the AI is wrong (guardrails)"):
        gr.Markdown("Inject a known hallucination into the LLM output and watch the fact-checker reject it. "
                    "The user only ever sees a validated explanation (repair → deterministic fallback).")
        with gr.Row():
            gwin = gr.Number(value=0, label="Window #", precision=0)
            fault = gr.Dropdown(FAULTS, value="number_fabrication", label="Injected fault")
            gbtn = gr.Button("Inject & check", variant="primary")
        raw_out = gr.Textbox(label="Raw (faulty) LLM output", lines=3)
        viol = gr.Textbox(label="Guardrail violations", lines=3)
        src = gr.Textbox(label="Source of explanation shown to user")
        final = gr.Textbox(label="Explanation shown to user", lines=3)
        gbtn.click(playground, [gwin, fault], [raw_out, viol, src, final])
    with gr.Tab("3 · Traffic context (YOLOv8n)"):
        with gr.Row():
            img_in = gr.Image(label="Road image (blank = sample)", type="numpy")
            img_out = gr.Image(label="Detections")
        cnt = gr.JSON(label="Counts")
        gr.Button("Detect").click(detect, img_in, [img_out, cnt])
    with gr.Tab("About"):
        gr.Markdown(open(C.ROOT / "docs" / "00_overview.md", encoding="utf-8").read() if (C.ROOT / "docs" / "00_overview.md").exists() else "")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
