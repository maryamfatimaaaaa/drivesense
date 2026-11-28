# 04 · The generative explanation layer

## 4.1 Evidence packet (the only thing the LLM sees)
Built in `pipeline.build_evidence`. Example (window T05_w011, high risk):
```json
{"road_type":"secondary","window_seconds":10,"speed_limit_kmh":50,"risk_level":"high",
 "scores":{"p_low":0.04,"p_medium":0.61,"p_high":0.35,"anomaly":0.89,"confidence":0.61},
 "features":{"speed_mean":32.64,"speed_std":4.36,"speed_max":38.66,"ax_min":-4.22,"ax_max":2.52,
             "yaw_abs_max":1.21,"hard_brake_count":1,"sudden_accel_count":0,"swerve_count":1,
             "heading_change_deg":39.77,"pct_over_limit":0},
 "events":[{"type":"hard_brake","t_start":1.6,"t_end":2.0,"peak":-3.95,"unit":"m/s^2","speed_kmh":29.1},
           {"type":"swerve","t_start":4.2,"t_end":4.9,"peak":1.21,"unit":"rad/s","speed_kmh":29.8}],
 "traffic":{"cars":4.4,"motorcycles":3.3,"trucks":0.0,"buses":0.3,"pedestrians":0.3},
 "top_factors_shap":[{"feature":"longitudinal accel std","value":1.38,"contribution":0.15}, "..."],
 "unusual_features_vae":["share of time over limit","max yaw rate (rad/s)"],
 "rules":[{"id":"R07","title":"Safe following distance","text":"..."},{"id":"R13"},{"id":"R08"}]}
```
Design choices: rounded numbers (fewer digits to copy wrongly); no GPS coordinates, driver ID, vehicle or video frames (privacy, P1); the decision is given, not asked for (A5).

## 4.2 Knowledge base (`knowledge_base/rules.json`), 20 entries
| Type | Rules |
|---|---|
| Legal: speed limits, tagged by road type | R01 Islamabad highways 80/65 · R02 avenues 70/65 · R03 other major roads 50 · R04 school/hospital zones 30/25 · R05 motorway 120/110 · R06 national highway 100/90 |
| Legal: conduct | R10 lane changing · R11 lane discipline · R12 overtaking · R16 turning · R17 pedestrians/crossings |
| Guidelines (defensive driving) | R07 3-second gap · R08 harsh braking · R09 smooth acceleration · R13 motorcycles · R14 heavy vehicles · R15 steady speed · R18 speed for conditions |
| Deliberate distractors (not observable) | R19 mobile phone · R20 seat belts: used to test that retrieval never surfaces them |

Each entry has an id, title, text, tags, `road_types`, the numbers it contains, and a source. Speed limits were checked against 2022–2026 news reports of the ICT notification and NHMP announcements. NHMP cut motorway limits to 100 km/h in March 2026 and restored 120 km/h in June 2026. **Fine amounts are deliberately excluded:** they change often and the system must not make penalty claims (G5). R03 is marked "verify current notification".

## 4.3 Retrieval
- **Query built from evidence, not from user text** (injection-proof). Event types map to phrases ("hard braking following distance", "swerve lane change weaving"). frac_over_limit > 0.2 → "speeding speed limit". speed_std > 6 → "inconsistent speed". heading > 60° → "sharp turn". ≥ 3 motorcycles → "motorcycles mixed traffic". ≥ 6 vehicles → "dense traffic". Trucks/buses and pedestrians add their own phrases.
- **Metadata filter:** rules whose `road_types` ≠ the window's road (and ≠ "any") are excluded.
- **Ranker:** Okapi BM25 (k1 = 1.2, b = 0.75) over title + text + tags (tags counted twice). Top 3 with score > 0.
- Why BM25 and not dense embeddings: 20 short documents with a controlled vocabulary; no model download (HuggingFace was unreachable); deterministic and explainable. Measured: BM25 + filter beats TF-IDF (R@3 0.95 vs 0.90), and the filter removes all wrong-road speed limits (0 vs 9).

## 4.4 Prompt (full system prompt, `llm.SYSTEM_PROMPT`)
```
You are the explanation writer of DriveSense, a driving-risk assistant for fleet managers in Pakistan.
You receive an EVIDENCE object produced by sensors, a road-facing camera and statistical models. Write a short, factual explanation.
STRICT RULES
1. Use ONLY facts that appear in EVIDENCE. Never invent numbers, events, places, rules or causes.
2. Every number you write must appear in EVIDENCE (rounding to 1 decimal place is allowed). Do not convert units.
3. Cite knowledge-base rules only by their id in square brackets, e.g. [R07], and only ids listed in EVIDENCE.rules.
4. The risk level was decided by the model. Write it exactly as EVIDENCE.risk_level ("Low risk", "Medium risk" or "High risk"). Never change it.
5. Never claim a crash, collision, accident or near miss. Never say the driver broke the law, committed an offence, or will be fined. Never judge the driver's character.
6. The system has NO driver-facing camera: never mention phone use, drowsiness, fatigue, intoxication, emotions or seat belts.
7. If traffic counts are present, mention them when they may explain the events.
8. 2-4 sentences of evidence, then ONE sentence that starts with "Advisory:" (Urdu: "مشورہ:") based on the cited rule.
9. Urdu must be natural Urdu in Urdu script. Western digits are fine.
Return ONLY a JSON object: {"risk_level": ..., "english": ..., "urdu": ..., "cited_rules": [...]}
```
User message: `EVIDENCE:\n<json>`. On repair, the rejected violations are appended ("Your previous answer was REJECTED … for these reasons: …").

## 4.5 Providers and generation parameters
| Provider | Model | Settings |
|---|---|---|
| Gemini (REST `generateContent`) | `gemini-2.5-flash` | temperature 0.2, max 600 tokens, `responseMimeType: application/json`, 30 s timeout |
| Groq (OpenAI-compatible) | `llama-3.3-70b-versatile` | temperature 0.2, max 600 tokens, `response_format: json_object`, 30 s timeout |
| TemplateGenerator | deterministic | offline mode and guaranteed-safe fallback; English + hand-written Urdu templates |
Why temperature 0.2: explanations should be stable and factual, with a little variation for readability. Why JSON mode: it makes G1 (schema) reliable. Why no fine-tuning (LoRA): out of scope (proposal), and grounding plus guardrails address the main risk (hallucination) more cheaply.

## 4.6 Guardrails (`guardrails.py`)
| Check | What it rejects |
|---|---|
| G1 schema | non-JSON, missing fields |
| G2 decision | `risk_level` ≠ pipeline decision; text naming another level |
| G3 numbers | any number not in the evidence (±0.6 abs or 3 % rel; tighter for values < 5); numbers before **km/h, m/s², %, "events", vehicle nouns** must match a value of that type; Eastern-Arabic digits are normalised |
| G3b binding | "average/mean speed X", "max X", "standard deviation X", "strongest … X", "X% of the window" (and Urdu equivalents) must equal that exact field |
| G4 citations | `[Rxx]` not among the retrieved rules; or no citation at all |
| G5 banned claims | crash/collision/accident/near-miss; illegal/offence/violation/fine/penalty/challan/Rs/PKR; reckless/careless (English and Urdu patterns) |
| G6 unobservable | phone, drowsy, fatigue, drunk, distracted, angry, seat belt (EN + UR) |
| G7 events | mentioning hard braking, acceleration or swerving that was not detected (negations such as "No hard braking" are allowed); red light / wrong way / tailgating; motorcycles or trucks without video evidence |
| G8 language | Urdu field < 60 % Urdu-script letters; English field < 90 % Latin |
| G9 length | English > 120 words or Urdu > 160 |
**Flow:** generate → validate → (fail) one repair with the violation list → validate → (fail) TemplateGenerator output (itself validated). The UI shows the source (`groq` / `template` / `template_fallback` / `abstention`) and the full trace.

## 4.7 Why an LLM at all (vs only templates)?
The template writer is safe but rigid: it cannot prioritise, merge or contextualise combinations such as "braking was probably caused by dense motorcycles, not aggression". The space of combinations (events × traffic × rules × road) is large. The LLM provides fluent, prioritised bilingual text. The guardrails keep the facts identical to the template's, and the template is the safety net. Rating the 20 explanations (LLM vs template) will quantify that difference.
