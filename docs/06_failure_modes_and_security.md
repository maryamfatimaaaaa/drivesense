# 06 · When the AI is wrong: failure modes, mitigations, security

## 6.1 Failure modes and what the system does
| # | Failure | Example | Detection | Response | Residual risk |
|---|---|---|---|---|---|
| F1 | Bad / missing sensor data | phone loses data for 7 s | valid samples < 80 % | **abstain**: "too little sensor data, review manually" | data gaps still bias features in partially filled windows |
| F2 | Sensor fault / out-of-distribution | 60 m/s² spike; GPS gap → fake 114° turn | feature > 6 σ from training | **abstain** (OOD) | subtle drift below 6 σ is not caught |
| F3 | Classifier unsure | probs 0.40 / 0.35 / 0.25 | max prob < 0.45 and anomaly < 0.9 | **abstain**, human review queue | ~21 % of windows go to humans |
| F4 | Classifier confidently wrong | normal highway driving flagged medium | not detectable at runtime | SHAP + events shown so a reviewer can disagree; advisory-only wording; feedback channel | measured: 62 % false flags on normal highway windows (surrogate) |
| F5 | LLM invents a number / event / rule | "speed averaged 71.9 km/h" when it was 52.5 | G3, G3b, G4, G7 | one repair → deterministic fallback | paraphrases not covered by the patterns |
| F6 | LLM over-claims | "near miss", "illegal, Rs 2,500 fine", "driver was drowsy" | G5, G6 | repair → fallback | new wording outside the patterns |
| F7 | LLM changes the decision | "Low risk" when the model said high | G2 | repair → fallback | none known |
| F8 | Retrieval picks the wrong rule | 80 km/h highway limit cited on a city road | road-type metadata filter | the rule is never retrieved | KB rules can become outdated (limits changed twice in 2026) |
| F9 | Vision miscounts | rickshaw counted as a car; night or rain | none at runtime | counts presented as "on average per frame", never as fact about a specific vehicle; G7 forbids mentioning motorcycles without video | count error propagates to features |
| F10 | LLM / API unavailable | no key, timeout, rate limit | exception | offline writer; the UI states "provider unavailable" | lower fluency |
| F11 | Bias against a group | one driver or road type over-flagged | offline fairness slices (05 §5.4) | context features; per-road calibration (planned); human review | drivers outside the 4 in the data |

**Human-in-the-loop principle:** the output is *advisory*. It must not be used for automatic penalties, insurance pricing or firing decisions without human review of the cited evidence. The UI and every abstention message state this.

## 6.2 Security and abuse analysis
| Threat | Vector | Mitigation in this build |
|---|---|---|
| Prompt injection | text in an uploaded CSV ("ignore previous instructions…") | only numeric columns are read (`pd.to_numeric(errors="coerce")`); **no user string ever enters the prompt**; the retrieval query is generated from numbers; the KB is curated and read-only |
| Indirect injection via the KB | an edited rules.json | KB under version control; rules are trusted content; G4/G5 still apply to the output |
| Output manipulation of the decision | LLM persuaded to relabel | the decision is made before the LLM; G2 rejects any change |
| Data leakage to the LLM provider | location traces, identities | the prompt has no coordinates, IDs, images or timestamps-of-day; only window-level aggregates |
| API key exposure | key in code or logs | env var or password field; never written to disk or logs |
| Denial of service / cost | huge uploads | 1 fps video sampling, 10 s windows; the LLM is called only for non-abstained windows; future work: upload size limit and rate limiting |
| Model / data poisoning | retraining on manipulated labels | out of scope (no online learning); training is offline and reproducible from scripts |
| Privacy of road video | bystanders' faces and plates in road footage | video is processed locally; only counts leave the vision stage; no frames are stored in reports |
| Misuse as surveillance | ranking or punishing drivers | advisory wording; abstention; documented limitations; B2B contract terms (business plan) |
