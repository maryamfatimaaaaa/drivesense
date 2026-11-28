# 07 · Demo script (4–5 minutes, recorded walkthrough)

Setup before recording: `python app.py`, browser at http://127.0.0.1:7860, zoom 90 %. Optional: set `GROQ_API_KEY` so the "groq" writer is live (if not, say so; the UI shows a notice).

| Time | Screen | Say |
|---|---|---|
| 0:00–0:30 | Title of app | "DriveSense turns a phone's sensor log and dash-cam video into a risk level for every 10 seconds, and explains it in English and Urdu, citing Pakistani traffic rules. It's advisory, not enforcement." |
| 0:30–1:30 | Tab 1, sample `risky_secondary`, writer = template (or groq), **Assess** | Point at the windows table: six 10-s windows, risk, confidence, anomaly. "The worst window is selected automatically." Show the red HIGH badge and its line: decision = classifier + VAE fusion. Show the SHAP bars: "these features pushed it to high." |
| 1:30–2:15 | Detected evidence + explanations | Read the detected events (type, time in the window, peak value) and the video counts (motorcycles per frame). Read the English explanation, then show the Urdu one. "Every number here is checked against the evidence before you see it; the cited rule R07 comes from our 20-rule knowledge base." Expand the guardrail trace. |
| 2:15–2:45 | sample `normal_secondary` → Assess | Mostly LOW. "Dense traffic is reported as context, not blamed on the driver." |
| 2:45–3:30 | sample `corrupted` → Assess | Windows show NEEDS HUMAN REVIEW. Open window 1 (too little sensor data), window 2 (the GPS gap creates a fake 114° turn → out-of-distribution) and window 4 (impossible 60 m/s² spike → out-of-distribution). "When the input is bad, or the model isn't confident, DriveSense refuses to guess." |
| 3:30–4:20 | Tab 2 "When the AI is wrong" | Window 0, fault `number_fabrication` → Inject. Show the faulty text and the violation "states speed mean = … but evidence says …", then the source `template_fallback` and the safe text. Repeat quickly with `near_miss` and `driver_state`. "All 9 fault types are caught in our tests, with zero false alarms on correct text." |
| 4:20–4:45 | Tab 3 YOLO | Detect on the sample image: bus and pedestrians boxed. "On real dash-cam video we sample 1 frame per second and count cars, motorcycles and trucks." |
| 4:45–5:00 | — | "Limitations: results so far are on a surrogate copy of the dataset; next step is the real V-SenseDrive data and rating 20 LLM explanations." |
