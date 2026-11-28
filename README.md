# DriveSense PK — explainable driving-risk assessment for Pakistani roads

FAST NUCES Islamabad · Generative AI · Fall 2026 · Manahil (23i-3000), Maryam Fatima (23i-3007)

DriveSense takes a smartphone sensor log (plus optional road-facing video). It outputs a risk level (low / medium / high) for every 10-second window, and an evidence-grounded explanation in **English and Urdu** that cites Pakistani traffic rules. Every explanation is fact-checked before it is shown. When the system is unsure, it says so and refers the window to a human.

```
sensor CSV ─► Stage 1 windows + features + events ─┐
video mp4  ─► Stage 2 YOLOv8n traffic counts ──────┤
                                                    ├► Stage 3 XGBoost + VAE fusion ─► risk level / abstain
                                                    │        └► SHAP top factors
                                                    └► Stage 4 evidence ─► RAG (20 rules) ─► LLM ─► guardrails ─► EN + UR report
```

## ⚠️ Read this first: real data vs surrogate data
The V-SenseDrive PK dataset (sensors + 85 GB of video) is on Google Drive. It could not be downloaded in the build environment. Every number in `results/` was therefore produced on a **schema-matched surrogate dataset** (`drivesense/synth.py`). The surrogate has the same scale (47 trips, 4 drivers, ~11 h), the same columns, and the same label definitions as the paper. These numbers **validate the pipeline**. They are **not findings about Pakistani drivers.** Re-run on the real data before reporting results (see "Run on the real dataset" below). The YOLOv8n stage *was* tested on real images.

## Quick start (local machine, Python 3.10+)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.run_all                 # surrogate data -> windows, LODO eval, GenAI eval, samples (~20 min on CPU)
python app.py                             # open http://127.0.0.1:7860
```
`models/yolov8n.pt` is included. If it is missing, Ultralytics downloads it automatically.
Optional hosted LLM: `export GROQ_API_KEY=...` (Llama 3.3 70B) or `export GEMINI_API_KEY=...` (Gemini 2.5 Flash). You can also paste a key into the app. Without a key the app uses the deterministic offline writer, and says so in the UI.

Run the tests: `python -m pytest -q tests` (14 tests: guardrails, retrieval filter, abstention).

## Run on the real dataset
1. Download the release linked in arXiv:2509.18187 (Google Drive).
2. Check the column names against `drivesense/loader.py::COLUMN_MAP` and the folder layout against `TRIP_GLOB`. Create `metadata.csv` with `trip_id, driver_id, road_type, session_label`.
3. `python -m scripts.s04_vision --videos <root>/video` caches YOLO counts at 1 fps (run this once; it is the slow step).
4. `python -m scripts.run_all --data real --root <root>`.

## Repository map
| Path | What |
|---|---|
| `drivesense/config.py` | **every** parameter (thresholds, model hyper-parameters, guardrail tolerances) |
| `drivesense/synth.py` | surrogate generator (clearly marked) |
| `drivesense/loader.py` | adapter for the real V-SenseDrive export |
| `drivesense/features.py` | Stage 1: windows, 31 features, event detector, paper Table 5 rule labels |
| `drivesense/vision.py` | Stage 2: YOLOv8n traffic counting + cache |
| `drivesense/vae.py`, `models.py` | Stage 3: VAE anomaly model, XGBoost, late fusion, abstention |
| `drivesense/rag.py`, `knowledge_base/rules.json` | Stage 4: BM25 retrieval over 20 curated rules |
| `drivesense/llm.py` | prompt, Gemini / Groq clients, offline writer, fault injector |
| `drivesense/guardrails.py` | 9 output checks (G1–G9) |
| `drivesense/pipeline.py` | end-to-end `DriveSense.assess_window / assess_upload` |
| `app.py` | Gradio demo (assess · guardrail playground · YOLO) |
| `scripts/` | reproducible experiment runners |
| `results/` | all metrics (JSON/CSV), figures, the human rating sheet |
| `docs/` | design documentation (start with `docs/00_overview.md`) |
