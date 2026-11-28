# 03 · Models: parameters and rationale

All values live in `drivesense/config.py`. Random seed 42 everywhere.

## 3.1 Stage 2: YOLOv8n traffic counter (`vision.py`)
| Parameter | Value | Why |
|---|---|---|
| weights | `yolov8n.pt`, COCO-pretrained, **inference only** | smallest YOLOv8 (3.2 M params); no Pakistani labels exist to fine-tune on; fits the 2-week scope |
| classes kept | person 0, bicycle 1, car 2, motorcycle 3, bus 5, truck 7 | the road users that matter for mixed traffic |
| confidence / IoU | 0.35 / 0.5 | 0.35 keeps partly occluded motorcycles; NMS IoU is the library default |
| input size | 640 | default; 1080p frames are letter-boxed |
| sampling | 1 frame / s | 10 frames per window is enough for a mean density; 30× cheaper than full rate |
| caching | parquet per trip | 11.7 h of video is processed once |
| measured | 80–120 ms per frame on 2 CPU cores; bus.jpg → 1 bus + 3 persons ✓ |
**Known limitation:** COCO has no *rickshaw / qingqi* class. These appear as motorcycle or car, so counts are "vehicle-like objects", not a census. Possible future work: fine-tune on a small labelled Pakistani set.

## 3.2 Stage 3a: XGBoost risk classifier (`models.py`)
| Parameter | Value | Why |
|---|---|---|
| objective | `multi:softprob`, 3 classes | gives probabilities for fusion and abstention |
| n_estimators / max_depth / learning_rate | 300 / 4 / 0.05 | shallow trees and slow learning: ~3,000 windows from 3 drivers per fold overfit easily |
| subsample / colsample_bytree | 0.8 / 0.8 | row/column bagging regularisation |
| min_child_weight / reg_lambda | 3 / 1.0 | regularisation |
| tree_method | hist | fast on CPU |
| class imbalance | `compute_sample_weight("balanced")` | the optimised metric is macro-F1 |
| inputs | 24 sensor + 7 traffic features (fusion by concatenation) | proposal design; trees handle NaN when there is no video |
**Why XGBoost over the alternatives:** it is the strongest model in the paper's own baseline table; it is tabular and fast; SHAP TreeExplainer is exact and cheap. An MLP or GRU was weaker in the paper, and a deep model needs more than 4 drivers. Logistic regression and Random Forest are reported as baselines.

## 3.3 Stage 3b: VAE anomaly model (`vae.py`)
| Parameter | Value | Why |
|---|---|---|
| input | 24 **sensor** features only, standardised (scaler fit on training normal windows), clipped to ±10 σ | pilot: including traffic counts lowered anomaly AUROC (session 0.658 → 0.622, rule 0.826 → 0.758) because the VAE spent capacity on traffic noise (D3.4) |
| encoder | 24 → 64 → 32 → (μ, log σ²) ∈ ℝ⁸, ReLU | small: ~1,000–2,000 normal training windows |
| decoder | 8 → 32 → 64 → 24, linear output | Gaussian likelihood ⇒ MSE reconstruction |
| loss | Σ‖x − x̂‖² + β·KL, β = 1 with linear KL warm-up over 20 epochs | warm-up avoids posterior collapse |
| optimiser | Adam, lr 1e-3, weight decay 1e-5, batch 64 | standard |
| stopping | max 200 epochs, patience 20 on validation (rec + KL), 15 % of normal windows held out | final session model stopped at epoch ~100 (`results/figures/vae_training.png`) |
| inference | decode μ (no sampling) → per-window MSE | deterministic score |
| anomaly score | empirical CDF against held-out *normal* errors ∈ [0, 1] | interpretable: "more unusual than 89 % of normal windows" |
| training data | windows labelled *normal* in the active regime, training drivers only | proposal design; no test leakage |
| explanation | top-2 features by per-feature reconstruction error → "unusual features" in the evidence | makes the VAE explainable too |

**Why a VAE instead of an isolation forest or a plain autoencoder:** the VAE gives a probabilistic model of normal driving whose score does not depend on the weak risk labels (proposal). The KL term regularises the latent space better than a plain AE on small data. An isolation forest would be a reasonable cheaper baseline (future work).

## 3.4 Late fusion (proposal: "combine the classifier probability with the anomaly score")
- s_clf = 0.5·p(medium) + 1.0·p(high) ∈ [0, 1]: the expected ordinal risk.
- s = (1 − w)·s_clf + w·a, where a is the VAE anomaly percentile.
- level = low if s < t1, medium if s < t2, else high.
- **(w, t1, t2) are tuned by grid search** (w ∈ {0, 0.1, …, 0.5}, t ∈ {0.10, 0.125, …, 0.90}) to maximise macro-F1 on **inner LODO** predictions of the training drivers only. This is nested CV, and the test driver is never seen.
- Final session model: **w = 0.3, t1 = 0.53, t2 = 0.65**. Per outer fold w was 0.3 / 0.0 / 0.3 / 0.5: the fold-to-fold instability is itself a finding.
- Rule model: tuning chose w = 0, and the thresholds still lowered F1 (0.754 → 0.736). Rule classes are not ordinal: "aggressive" ≈ speeding and "risky" ≈ jerk noise. So the **deployed rule model uses argmax** (D3.7).

## 3.5 SHAP
`shap.TreeExplainer` on the XGBoost model (exact Tree SHAP). For each window we take the 4 features with the largest |SHAP| toward the *decided* class and put them in the evidence packet. The UI shows them as a signed bar chart.

## 3.6 Abstention thresholds
min confidence 0.45 (chosen from the coverage curve: 79 % coverage), OOD 6 σ, data validity 80 %. See 01_requirements_genai.md (A1–A3).
