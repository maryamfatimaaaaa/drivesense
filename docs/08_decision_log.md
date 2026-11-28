# 08 · Decision log

| ID | Decision | Alternatives considered | Why |
|---|---|---|---|
| D0.1 | Build and validate on a **schema-matched surrogate**; ship a real-data loader | wait for the data; random noise data | the dataset (Google Drive, 85 GB) was unreachable from the build sandbox; a surrogate with the paper's scale, columns and label rules lets every stage be tested; clearly marked everywhere |
| D0.2 | All parameters in one `config.py` | constants scattered in code | single source of truth for these docs |
| D1.1 | 10 s **non-overlapping** windows | 5 s stride overlap | overlap leaks near-duplicate windows into evaluation and inflates the window count; 10 s per proposal |
| D1.2 | Harmonise to 10 Hz | native ~25–50 Hz | the paper reports ~10 Hz effective cadence after merging; uniform grid simplifies jerk |
| D1.3 | Event thresholds −3.0 / +2.5 m/s², yaw 0.35 rad/s, ≥ 0.3 s | paper thresholds only | paper rules are row-level and noisy; events need duration to be explainable ("at 8.6 s") |
| D1.4 | Window rule label: risky if ≥ 10 % risky rows, else aggressive if ≥ 30 % | majority vote | majority vote nearly erased the rare risky class (0.3 %) |
| D1.5 | normal / aggressive / risky → low / medium / high | aggressive = high | follows the paper's taxonomy; documented as a modelling assumption |
| D1.6 | Recalibrated surrogate vibration noise (σ 0.75 / 0.45) | smooth signals | with smooth signals the paper's jerk rules never fired (risky 0.3 %); after calibration the distribution is 72/18/10 vs the paper's 62/26/12 |
| D2.1 | YOLOv8n, COCO, inference only, 1 fps, conf 0.35 | larger YOLO; fine-tuning; DETR | CPU budget; no local labels; 1 fps is enough for density |
| D2.2 | Report counts as "per-frame averages" | per-vehicle claims | detector errors; no tracking |
| D3.1 | XGBoost, depth 4, 300 trees, lr 0.05, balanced weights | MLP, GRU, RF | best tabular baseline in the paper; exact SHAP; small data |
| D3.2 | Leave-one-driver-out + **nested** tuning | random split | generalisation to unseen drivers is what matters; the random split leaks driver style |
| D3.3 | Report both label regimes | only rule labels | rule labels are near-tautological (speed bands); session labels are the honest test |
| D3.4 | VAE on **sensor features only** | sensor + traffic | pilot AUROC dropped with traffic features (0.658 → 0.622, 0.826 → 0.758) |
| D3.5 | VAE 24-64-32-8, β = 1, KL warm-up 20, early stopping | plain AE; isolation forest | probabilistic model of normal driving (proposal); warm-up prevents collapse |
| D3.6 | Anomaly score = empirical CDF vs held-out normal errors | raw MSE | scale-free, interpretable, comparable across folds |
| D3.7 | Ordinal late fusion for the **session** model (w = 0.3); **argmax** for the **rule** model | always fuse | fusion matched F1 and improved fairness on session labels; it hurt rule labels (non-ordinal classes) |
| D3.8 | Abstention τ = 0.45 | 0.5 (66 % coverage) | 79 % coverage keeps the human workload practical while cutting silent high → low misses from 41 % to 31 % |
| D3.9 | OOD = any feature > 6 σ | Mahalanobis; VAE score | simple, explainable, catches physically impossible values; the VAE score already flags milder anomalies |
| D4.1 | Retrieval query generated from evidence | embed the explanation or user text | prompt-injection-proof, deterministic |
| D4.2 | BM25 + road-type metadata filter | dense embeddings | 20 short documents; no model download; measured better than TF-IDF; the filter removed 9/20 wrong-road citations |
| D4.3 | No fine amounts in the KB | include fines | amounts change often; penalty claims are banned (G5) |
| D4.4 | Decision made *before* the LLM; the LLM only explains | LLM decides | the LLM cannot be trusted with numeric judgement; G2 enforces this |
| D4.5 | JSON output, T = 0.2, max 600 tokens | free text, T = 0.7 | parseability (G1); factual stability |
| D4.6 | 9-check validator + 1 repair + deterministic fallback | prompt-only guardrails | prompts reduce but don't eliminate hallucinations; a verifier gives a hard guarantee for the checked claim types |
| D4.7 | Unit typing and claim binding in G3 | plain number-set membership | measured: the set check missed 15 % (EN) / 21 % (UR) of fabricated numbers |
| D4.8 | Abstention messages are fixed text, never LLM-generated | let the LLM explain uncertainty | an uncertain decision is the worst time to add generative risk |
| D4.9 | Offline TemplateGenerator with hand-written Urdu | no fallback | the system always produces a safe, bilingual answer, even without network or API keys |
| D5.1 | Gradio UI with a "when the AI is wrong" tab | single page | makes the safety behaviour demonstrable live |
| D3.10 | Per-window SHAP from XGBoost's own `pred_contribs` instead of `shap.TreeExplainer` at runtime | the shap library | numerically identical (max difference 0.0); removes a version clash between older shap and XGBoost ≥ 3 that crashed the app on Windows/Python 3.10 |
| D4.10 | Made the guardrails robust to realistic LLM phrasing: SHAP values and event durations count as evidence; "strongest acceleration" and "strongest deceleration" are bound separately; `risk_level` "High risk" → "high" and `cited_rules` "[R07]" → "R07" are normalised; offence and fine sentences are stripped from the rule text sent to the LLM; banned words are listed in the prompt; the repair prompt includes the previous answer | stricter checks | with a live Groq key every answer fell back to the template. 2 of 6 hand-written, factually correct Llama-style answers were wrongly rejected; after the fix 6/6 pass, and injected-hallucination detection stays at 100 % with 0 % false positives (tests/fixtures) |
| D4.11 | Every LLM attempt (raw output + violations) is logged to `results/llm_attempts.jsonl`, and the UI shows why an answer was rejected | silent fallback | makes rejections debuggable and gives real data for the report |
| D5.2 | UI redesign: header, summary counts, colour-coded timeline, full-width risk banner (EN + UR label), side-by-side English/Urdu cards in Nastaliq, writer badge with rejection reasons, G1–G9 checklist | default Gradio layout | the safety behaviour must be visible to a non-technical reviewer |
