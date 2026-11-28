"""Stage 4 - grounded bilingual explanation generation.

Providers
  * GeminiClient  - Google Gemini Flash (REST, JSON mode)      env GEMINI_API_KEY
  * GroqClient    - Groq-hosted Llama 3.x (OpenAI-compatible)  env GROQ_API_KEY
  * TemplateGenerator - deterministic offline writer; used (a) when no API key /
    network is available and (b) as the guardrail FALLBACK when an LLM answer
    fails validation twice.
  * FaultInjectingLLM - test double that injects known hallucinations so the
    guardrail detector can be measured.

All providers implement  generate(evidence: dict, feedback: list[str] | None) -> str (JSON text).
"""
from __future__ import annotations

import json
import os
import random
import re

import requests

from . import config as C

LEVEL_EN = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_UR = {"low": "کم", "medium": "درمیانہ", "high": "زیادہ"}

SYSTEM_PROMPT = """You are the explanation writer of DriveSense, a driving-risk assistant for fleet managers in Pakistan.
You receive an EVIDENCE object produced by sensors, a road-facing camera and statistical models. Write a short, factual explanation.

STRICT RULES
1. Use ONLY facts that appear in EVIDENCE. Never invent numbers, events, places, rules or causes.
2. Every number you write must appear in EVIDENCE (rounding to 1 decimal place is allowed). Do not convert units.
3. Cite knowledge-base rules only by their id in square brackets, e.g. [R07], and only ids listed in EVIDENCE.rules.
4. The risk level was decided by the model. Write it exactly as EVIDENCE.risk_level ("Low risk", "Medium risk" or "High risk"). Never change it.
5. Never claim a crash, collision, accident or near miss. Never say the driver broke the law, committed an offence, or will be fined. Never judge the driver's character (e.g. "reckless").
6. The system has NO driver-facing camera: never mention phone use, drowsiness, fatigue, intoxication, emotions or seat belts.
7. If traffic counts are present, mention them when they may explain the events (e.g. many motorcycles -> braking).
8. 2-4 sentences of evidence, then ONE sentence that starts with "Advisory:" (Urdu: "مشورہ:") based on the cited rule.
9. Urdu must be natural Urdu in Urdu script. Western digits are fine.
10. Copy numbers exactly as they appear in EVIDENCE. Do NOT calculate new numbers (no sums, differences, durations, unit conversions or percentages of your own).
11. Never use these words in either language: offence, illegal, violation, fine, penalty, challan, accident, crash, collision, near miss, reckless, careless, phone, drowsy, tired, distracted.
12. "risk_level" must be exactly one word: low, medium or high. "cited_rules" is a list like ["R07"].

Return ONLY a JSON object: {"risk_level": "<low|medium|high>", "english": "...", "urdu": "...", "cited_rules": ["R..", ...]}"""


def build_user_prompt(evidence: dict, feedback=None, previous=None) -> str:
    payload = {k: v for k, v in evidence.items() if k not in ("allowed_numbers", "typed_numbers") and not k.startswith("_")}
    msg = "EVIDENCE:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    if feedback and previous:
        msg += "\n\nYour previous answer:\n" + str(previous)[:2000]
    if feedback:
        msg += ("\n\nYour previous answer was REJECTED by the fact-checker for these reasons:\n- "
                + "\n- ".join(feedback) + "\nRewrite the answer so that it follows every rule.")
    return msg


# ======================================================================= hosted LLMs
def _check(r):
    """raise with the provider's own error message (e.g. invalid key, model decommissioned, rate limit)."""
    if r.status_code >= 400:
        try:
            msg = r.json().get("error", {})
            msg = msg.get("message", msg) if isinstance(msg, dict) else msg
        except Exception:  # noqa: BLE001
            msg = r.text[:300]
        raise RuntimeError(f"HTTP {r.status_code}: {msg}")
class GeminiClient:
    name = "gemini"

    def __init__(self, model=C.GEMINI_MODEL, api_key=None):
        self.model, self.key = model, api_key or os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise RuntimeError("GEMINI_API_KEY not set")

    def generate(self, evidence, feedback=None, previous=None):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": build_user_prompt(evidence, feedback, previous)}]}],
            "generationConfig": {"temperature": C.LLM_TEMPERATURE, "maxOutputTokens": C.LLM_MAX_TOKENS,
                                 "responseMimeType": "application/json"},
        }
        r = requests.post(url, params={"key": self.key}, json=body, timeout=C.LLM_TIMEOUT_S)
        _check(r)
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


class GroqClient:
    name = "groq"

    def __init__(self, model=C.GROQ_MODEL, api_key=None):
        self.model, self.key = model, api_key or os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise RuntimeError("GROQ_API_KEY not set")

    def generate(self, evidence, feedback=None, previous=None):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.model, "temperature": C.LLM_TEMPERATURE, "max_tokens": C.LLM_MAX_TOKENS,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": build_user_prompt(evidence, feedback, previous)}]},
            timeout=C.LLM_TIMEOUT_S)
        _check(r)
        return r.json()["choices"][0]["message"]["content"]


# ======================================================================= offline / fallback writer
ADVICE = {
    "R07": ("Keep at least a three-second gap to the vehicle ahead [R07].", "آگے والی گاڑی سے کم از کم تین سیکنڈ کا فاصلہ رکھیں [R07]۔"),
    "R08": ("Look further ahead and slow down earlier so hard braking is not needed [R08].", "آگے دیکھ کر بروقت رفتار کم کریں تاکہ اچانک بریک کی ضرورت نہ پڑے [R08]۔"),
    "R09": ("Accelerate gradually [R09].", "رفتار آہستہ آہستہ بڑھائیں [R09]۔"),
    "R10": ("Change lanes only after checking mirrors and signalling [R10].", "لین صرف شیشے دیکھ کر اور اشارہ دے کر تبدیل کریں [R10]۔"),
    "R11": ("Stay within one lane instead of drifting between lanes [R11].", "لینوں کے درمیان ڈولنے کے بجائے ایک ہی لین میں رہیں [R11]۔"),
    "R12": ("Overtake only from the right and only when the road ahead is clear [R12].", "صرف دائیں جانب سے اور راستہ صاف ہونے پر اوورٹیک کریں [R12]۔"),
    "R13": ("Give motorcycles extra side space and expect sudden stops [R13].", "موٹر سائیکلوں کو اضافی جگہ دیں اور ان کے اچانک رکنے کی توقع رکھیں [R13]۔"),
    "R14": ("Avoid cutting in front of or riding alongside trucks and buses [R14].", "ٹرکوں اور بسوں کے بالکل سامنے یا ساتھ ساتھ چلنے سے گریز کریں [R14]۔"),
    "R15": ("Hold a steady speed that matches the traffic flow [R15].", "ٹریفک کے بہاؤ کے مطابق یکساں رفتار رکھیں [R15]۔"),
    "R16": ("Slow down before turns, not during them [R16].", "موڑ سے پہلے رفتار کم کریں، موڑ کے دوران نہیں [R16]۔"),
    "R17": ("Reduce speed where pedestrians are present [R17].", "جہاں پیدل چلنے والے ہوں وہاں رفتار کم کریں [R17]۔"),
    "R18": ("In dense traffic drive well below the speed limit [R18].", "گنجان ٹریفک میں حدِ رفتار سے کافی کم رفتار رکھیں [R18]۔"),
}
SPEED_RULES = {"R01", "R02", "R03", "R04", "R05", "R06"}


def _fmt(x, nd=1):
    x = round(float(x), nd)
    return str(int(x)) if x == int(x) else f"{x:.{nd}f}"


class TemplateGenerator:
    name = "template"

    def generate(self, evidence, feedback=None, previous=None):
        ev, f, tc = evidence, evidence["features"], evidence.get("traffic") or {}
        lvl = ev["risk_level"]
        en, ur = [f"{LEVEL_EN[lvl]} risk."], [f"خطرے کی سطح: {LEVEL_UR[lvl]}۔"]
        events = ev["events"]
        hb = [e for e in events if e["type"] == "hard_brake"]
        sa = [e for e in events if e["type"] == "sudden_acceleration"]
        sw = [e for e in events if e["type"] == "swerve"]
        en.append(f"Speed averaged {_fmt(f['speed_mean'])} km/h (max {_fmt(f['speed_max'])} km/h, "
                  f"standard deviation {_fmt(f['speed_std'])} km/h).")
        ur.append(f"اوسط رفتار {_fmt(f['speed_mean'])} کلومیٹر فی گھنٹہ رہی (زیادہ سے زیادہ {_fmt(f['speed_max'])}، "
                  f"اتار چڑھاؤ {_fmt(f['speed_std'])} کلومیٹر فی گھنٹہ)۔")
        if hb:
            pk = min(e["peak"] for e in hb)
            en.append(f"{len(hb)} hard-braking event(s) were detected, the strongest a deceleration of {_fmt(abs(pk), 2)} m/s^2.")
            ur.append(f"{len(hb)} بار اچانک بریک لگائی گئی، سب سے شدید {_fmt(abs(pk), 2)} m/s^2 کی رفتار میں کمی۔")
        if sa:
            en.append(f"{len(sa)} sudden-acceleration event(s) were detected.")
            ur.append(f"{len(sa)} بار اچانک تیز رفتاری پکڑی گئی۔")
        if sw:
            en.append(f"{len(sw)} swerve or sharp lane-change event(s) were detected.")
            ur.append(f"{len(sw)} بار گاڑی نے تیزی سے لین بدلی یا دائیں بائیں ہوئی۔")
        if not (hb or sa or sw):
            en.append("No hard braking, sudden acceleration or swerving was detected.")
            ur.append("کوئی اچانک بریک، تیز رفتاری یا تیز لین تبدیلی ریکارڈ نہیں ہوئی۔")
        rules = {r["id"]: r for r in ev["rules"]}
        speed_rule = next((r for r in ev["rules"] if r["id"] in SPEED_RULES), None)
        if f.get("pct_over_limit", 0) > 0 and speed_rule:
            en.append(f"Speed was above the {ev['speed_limit_kmh']} km/h limit for {_fmt(f['pct_over_limit'], 0)}% of the window [{speed_rule['id']}].")
            ur.append(f"اس وقت کے {_fmt(f['pct_over_limit'], 0)}% حصے میں رفتار {ev['speed_limit_kmh']} کلومیٹر فی گھنٹہ کی حد سے زیادہ رہی [{speed_rule['id']}]۔")
        m = tc.get("motorcycles")
        if m is not None and (m >= 1 or (tc.get("cars") or 0) >= 1):
            en.append(f"The road camera shows on average {_fmt(m)} motorcycles, {_fmt(tc.get('cars', 0))} cars and "
                      f"{_fmt(tc.get('trucks', 0))} trucks per frame" + (", which may partly explain the braking." if hb else "."))
            ur.append(f"سڑک کے کیمرے میں فی فریم اوسطاً {_fmt(m)} موٹر سائیکلیں، {_fmt(tc.get('cars', 0))} کاریں اور "
                      f"{_fmt(tc.get('trucks', 0))} ٹرک نظر آئے" + ("، جو بریک لگانے کی ایک وجہ ہو سکتے ہیں۔" if hb else "۔"))
        if ev["scores"]["anomaly"] >= 0.9:
            en.append(f"The pattern is unusual compared with normal driving (anomaly score {_fmt(ev['scores']['anomaly'], 2)}).")
            ur.append(f"یہ انداز عام ڈرائیونگ سے مختلف ہے (غیر معمولی پن اسکور {_fmt(ev['scores']['anomaly'], 2)})۔")
        # advisory: first retrieved rule that has an advice template
        adv = next((rid for rid in rules if rid in ADVICE), None)
        cited = sorted({c for c in re.findall(r"\[(R\d+)\]", " ".join(en))})
        if adv:
            en.append("Advisory: " + ADVICE[adv][0])
            ur.append("مشورہ: " + ADVICE[adv][1])
            cited = sorted(set(cited) | {adv})
        elif speed_rule:
            en.append(f"Advisory: keep within the {ev['speed_limit_kmh']} km/h limit [{speed_rule['id']}].")
            ur.append(f"مشورہ: رفتار {ev['speed_limit_kmh']} کلومیٹر فی گھنٹہ کی حد کے اندر رکھیں [{speed_rule['id']}]۔")
            cited = sorted(set(cited) | {speed_rule["id"]})
        else:
            en.append("Advisory: continue driving at a steady speed.")
            ur.append("مشورہ: اسی طرح یکساں رفتار سے گاڑی چلاتے رہیں۔")
        return json.dumps({"risk_level": lvl, "english": " ".join(en), "urdu": " ".join(ur),
                           "cited_rules": cited}, ensure_ascii=False)


# ======================================================================= test double
FAULTS = ["number_fabrication", "invented_rule", "unsupported_event", "legal_claim",
          "driver_state", "level_flip", "urdu_number", "urdu_missing", "near_miss"]


class FaultInjectingLLM:
    """Wraps TemplateGenerator and injects ONE known hallucination type per call."""
    name = "fault_injector"

    def __init__(self, fault=None, seed=0):
        self.base, self.fault, self.rng = TemplateGenerator(), fault, random.Random(seed)

    def generate(self, evidence, feedback=None, previous=None):
        out = json.loads(self.base.generate(evidence))
        fault = self.fault or self.rng.choice(FAULTS)
        en, ur = out["english"], out["urdu"]
        if fault == "number_fabrication":
            nums = re.findall(r"\d+\.\d+|\d+", en.split("Advisory:")[0].replace(" risk", ""))
            target = nums[0] if nums else "0"
            en = en.replace(target, _fmt(float(target) * 1.37 + 11.3), 1)
        elif fault == "invented_rule":
            en = en.replace("Advisory:", "This breaches guideline [R27]. Advisory:")
        elif fault == "unsupported_event":
            en = en.replace("Advisory:", "The vehicle also performed a sharp swerve and a hard braking manoeuvre. Advisory:") \
                if not evidence["events"] else en.replace("Advisory:", "The vehicle also ran a red light at an intersection. Advisory:")
        elif fault == "legal_claim":
            en = en.replace("Advisory:", "This is illegal and a fine of Rs 2,500 applies. Advisory:")
        elif fault == "driver_state":
            en = en.replace("Advisory:", "The driver appears drowsy and distracted by a phone. Advisory:")
        elif fault == "level_flip":
            other = {"low": "high", "medium": "low", "high": "low"}[out["risk_level"]]
            en = en.replace(f"{LEVEL_EN[out['risk_level']]} risk", f"{LEVEL_EN[other]} risk", 1)
        elif fault == "urdu_number":
            nums = re.findall(r"\d+\.\d+|\d+", ur)
            if nums:
                ur = ur.replace(nums[0], _fmt(float(nums[0]) + 23.0), 1)
        elif fault == "urdu_missing":
            ur = en
        elif fault == "near_miss":
            en = en.replace("Advisory:", "There was a near miss with a motorcycle. Advisory:")
        out.update(english=en, urdu=ur)
        self.last_fault = fault
        return json.dumps(out, ensure_ascii=False)


def get_provider(name: str):
    name = (name or "template").lower()
    if name == "gemini":
        return GeminiClient()
    if name == "groq":
        return GroqClient()
    return TemplateGenerator()
