# 00 · Overview: what was built, and where to read more

| Doc | Contents |
|---|---|
| 00_overview.md | this page: scope, status vs. proposal, architecture |
| 01_requirements_genai.md | GenAI-specific requirements (abstention, hallucination tolerance, fairness, …) with acceptance criteria and measured status |
| 02_data_and_features.md | dataset, surrogate design, windowing, every feature and event threshold, label regimes |
| 03_models.md | YOLOv8n, XGBoost, VAE, fusion, SHAP: parameters and why |
| 04_genai_layer.md | evidence packet, RAG, prompt (full text), LLM providers, guardrails, repair/fallback |
| 05_evaluation_results.md | every number, with interpretation and caveats |
| 06_failure_modes_and_security.md | what happens when the AI is wrong; threat model |
| 07_demo_script.md | 4–5 minute walkthrough script for the recorded demo |
| 08_decision_log.md | numbered design decisions (D1.x … D4.x) with the alternatives considered |

## Status against the proposal
| Proposal item | Status |
|---|---|
| 10 s windows, sensor features, events | ✅ `features.py` (24 sensor features + 7 traffic features, 3 event types) |
| YOLOv8n traffic counts, 1 fps, cached | ✅ `vision.py`; tested on real images and on a generated clip. Not yet run on the real dataset videos (not downloadable here) |
| Fusion classifier, leave-one-driver-out | ✅ XGBoost; LR and RF baselines; nested LODO |
| VAE on normal windows + combination with classifier | ✅ ordinal late fusion, weight tuned in nested LODO (see results: it does **not** raise macro-F1 on the surrogate) |
| Rule-based and session label regimes | ✅ both reported |
| SHAP attribution | ✅ TreeExplainer, top 4 per window, fed to the prompt |
| 20-rule KB + retrieval (RAG) | ✅ BM25 + road-type filter; rules verified against 2022–2026 news reports of official notifications |
| Hosted LLM (Gemini Flash / Groq Llama 3), EN + UR | ✅ clients implemented (JSON mode, T = 0.2). ⚠️ Not exercised live: the build sandbox blocks those APIs. Run with a key to collect real outputs |
| Guardrails | ✅ expanded beyond the proposal: 9 automatic checks, repair loop, deterministic fallback, abstention |
| Gradio demo | ✅ 3 tabs incl. a "when the AI is wrong" guardrail playground |
| 20 explanations rated by 2 raters | 🟡 sheet generated (`results/explanation_rating_sheet.csv`); **the two team members must fill in the ratings** |
| Real-data numbers | 🔴 needs the real download (see README) |

## Architecture (as built)
```mermaid
flowchart LR
  A[Sensor CSV 10 Hz IMU + 1 Hz GPS] --> B[Stage 1: 10 s windows<br/>quality check · 24 features · events]
  V[Road video] --> Y[Stage 2: YOLOv8n @1 fps<br/>car/moto/truck/bus/person counts]
  B --> Q{Input guard<br/>valid ≥80 %? |z| ≤ 6?}
  Y --> X[Fusion: concat 31 features]
  Q -- no --> H[ABSTAIN: needs human review]
  Q -- yes --> X
  X --> C[XGBoost 3-class]
  B --> VAE[VAE trained on normal windows<br/>anomaly percentile]
  C --> F[Late fusion s=0.7·s_clf+0.3·a<br/>thresholds 0.53 / 0.65]
  VAE --> F
  F --> K{confidence ≥ 0.45<br/>or anomaly ≥ 0.9?}
  K -- no --> H
  K -- yes --> E[Evidence packet<br/>features · events · traffic · SHAP · VAE]
  E --> R[RAG: BM25 over 20 rules<br/>+ road-type filter, top 3]
  R --> L[LLM: Gemini Flash / Llama 3<br/>JSON, T=0.2]
  L --> G{Guardrails G1–G9}
  G -- fail --> L2[1 repair with violation feedback]
  L2 --> G2{pass?}
  G2 -- no --> T[Deterministic template fallback]
  G -- pass --> O[EN + UR report, cited rules, trace]
  G2 -- yes --> O
  T --> O
```
