# 05 · Evaluation results (surrogate data, so these validate the pipeline, not the domain)

Raw files: `results/classification.json`, `results/genai_eval.json`, `results/vision_check.json`, `results/data_stats.json`, `results/rag_scenarios.csv`, `results/oof_*.csv`, `results/figures/`.

## 5.1 Protocol
- **Leave-one-driver-out (LODO)**, 4 folds. Each fold trains on 3 drivers and tests on the unseen 4th. Out-of-fold predictions are pooled, then macro-F1 is computed.
- Fusion parameters are tuned with **nested** LODO inside the training drivers.
- 3,919 windows with ≥ 80 % valid samples.

## 5.2 Classification and ablations (macro-F1 / accuracy)
| Model | Session labels | Rule labels |
|---|---|---|
| Majority class | 0.198 / 0.423 | 0.280 / 0.723 |
| Logistic regression (sensor + traffic) | 0.396 / 0.416 | 0.696 / 0.724 |
| Random forest (sensor + traffic) | 0.395 / 0.414 | **0.755** / 0.844 |
| XGBoost, sensor only | 0.395 / 0.415 | **0.755** / 0.843 |
| XGBoost, sensor + traffic | **0.402** / 0.418 | 0.754 / 0.846 |
| … + tuned ordinal thresholds (no VAE) | 0.392 / 0.401 | 0.736 / 0.831 |
| XGBoost sensor only + VAE fusion | 0.382 / 0.408 | 0.736 / 0.828 |
| **FULL: sensor + traffic + VAE fusion** | 0.392 / 0.419 | 0.736 / 0.831 |
| (extra) VAE score stacked as an XGBoost feature | 0.395 | n/a |
| Reference: proposal's paper baseline (LODO) | ≈ 0.39 | ≈ 0.78 |

Per-class F1 of the FULL session model: low 0.545, medium 0.329, high 0.302. Confusion matrix (rows = true low/med/high): [[961, 470, 226], [489, 398, 342], [422, 326, 285]].

**Interpretation (honest):**
1. Session labels are hard: every model sits at ≈ 0.40, the same as the paper reports. The diagnostic explains why. Measured against the surrogate's *latent expressed behaviour*, the FULL model scores 0.495. Much of the "error" is label noise: aggressive trips contain long stretches of normal driving.
2. Rule labels are easy (0.75): they are deterministic functions of speed and jerk, as the proposal warned.
3. Traffic context adds +0.007 F1 on session labels (0.395 → 0.402) and nothing on rule labels. That is small, but its main effect is on fairness (5.4).
4. **The VAE does not raise macro-F1** in either regime, whether used for late fusion or stacking. Collapsing three probabilities into one ordinal score loses information, and the fused thresholds transfer poorly between drivers: the tuned w per fold was 0.3, 0, 0.3, 0.5. We keep the VAE for what it does provide (5.3): a label-free anomaly signal, explanation evidence ("unusual features"), and an escalation input for abstention. For the rule model we switched the decision to argmax (D3.7).

## 5.3 VAE as a label-free detector
AUROC for separating normal from non-normal windows (anomaly score only, LODO): **0.616** for session labels and **0.700** for rule labels (chance = 0.5). The VAE learned something about risky driving without using any risk labels, but on its own it is weak.

## 5.4 Fairness slices (session labels, LODO)
| Slice | XGB sensor-only | FULL |
|---|---|---|
| per-driver macro-F1 (D1 / D2 / D3 / D4) | 0.365 / 0.306 / 0.472 / 0.416 | 0.336 / 0.321 / 0.437 / 0.441 |
| driver F1 gap (max − min) | 0.166 | **0.120** |
| normal windows falsely flagged, highway | 0.733 | **0.623** |
| normal windows falsely flagged, secondary | 0.302 | 0.308 |
| road false-flag gap | 0.431 | **0.315** |
| false-flag rate, driver D2 (worst) | 0.676 | 0.645 |
The full model is *fairer* across drivers and road types at equal macro-F1. A 62 % false-flag rate on normal highway driving is still unacceptable for deployment (see 06). Rule labels: highway F1 0.98 vs secondary 0.62 (sensor-only); the FULL rule model widens this gap, which is another reason for argmax.

## 5.5 Abstention (selective prediction), FULL session model
| min confidence τ | coverage | macro-F1 on answered | accuracy | high-risk windows silently called "low" |
|---|---|---|---|---|
| 0 (only data/OOD checks) | 98.7 % | 0.394 | 0.422 | 40.7 % |
| **0.45 (deployed)** | **78.9 %** | **0.409** | 0.433 | **31.2 %** |
| 0.50 | 66.0 % | 0.415 | 0.434 | 26.3 % |
| 0.65 | 35.4 % | 0.432 | 0.433 | 9.4 % |
Abstention mostly reduces the most harmful error (a high-risk window reported as low), more than it raises F1. Rule model at τ = 0.7: coverage 81 %, F1 0.787, accuracy 0.90.

## 5.6 RAG retrieval (20 hand-labelled scenarios, `results/rag_scenarios.csv`)
| Method | P@3 | R@3 | Hit@1 | wrong-road speed rule | unobservable rule |
|---|---|---|---|---|---|
| **BM25 + road filter (used)** | **0.767** | **0.950** | **1.00** | **0** | **0** |
| BM25, no filter | 0.700 | 0.933 | 0.95 | 9 | 0 |
| TF-IDF cosine | 0.683 | 0.900 | 0.95 | 9 | 0 |
| random 3 | 0.133 | 0.175 | 0.20 | 10 | 4 |
Gold labels were written by the developer, so the team should review the CSV. RAG grounding (explanations that cite ≥ 1 retrieved rule): 100 %.

## 5.7 Guardrails (300 random windows → 53 abstained [49 low confidence, 3 too little data, 1 OOD] → 247 explained)
| Injected fault | detection |
|---|---|
| number fabrication (EN) | 100 % (84.6 % with plain number-set check → 94.3 % with unit typing → 100 % with claim binding) |
| number fabrication (UR) | 100 % (79.4 % → 87.5 % → 100 %) |
| invented rule id, unsupported event, legal claim + fine, driver state (drowsy/phone), level flip, English pasted into Urdu, near miss | 100 % each |
| **false positives on clean outputs** | **0 %** |
| end-to-end with a random-fault provider (150 windows) | 0 hallucinations shown; 150/150 replaced by the validated fallback after a failed repair |
The development history matters: the first version let 6 % of fabricated numbers through, because a fake value can coincide with some other legitimate number. That is why numbers are bound to their unit and to the named quantity.

## 5.8 Vision smoke test
YOLOv8n on `bus.jpg`: 1 bus + 3 persons (120 ms); on `zidane.jpg`: 2 persons (83 ms); 12-s generated clip: 12 frames sampled, processed in 1.6 s.

## 5.9 What still has to be done by the team
1. Run on the real dataset and replace every table above.
2. Run `s03_eval_genai --provider groq` (or gemini) to measure the guardrails on real LLM text, and the repair success rate.
3. Fill `results/explanation_rating_sheet.csv` (2 raters × 20 explanations × faithfulness / actionability / Urdu fluency, 1–5) and report the means and Cohen's κ.
