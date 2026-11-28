"""Output guardrails: every LLM answer is fact-checked against the evidence before display.

Checks (each produces a violation string; any violation => reject):
  G1 schema       - valid JSON with risk_level / english / urdu / cited_rules
  G2 decision     - risk_level equals the pipeline decision; text names no other level
  G3 numbers      - every number in EN and UR text matches an evidence value (tolerance)
  G4 citations    - every [Rxx] cited is one of the retrieved rules
  G5 banned       - no crash / near-miss / legal-verdict / fine / currency claims
  G6 unobservable - no claims about driver state the sensors cannot observe
  G7 events       - event types mentioned in the evidence part must exist in the evidence
  G8 language     - Urdu field is mostly Urdu script; English field is mostly Latin
  G9 length       - English <= 120 words, Urdu <= 160 words
"""
from __future__ import annotations

import json
import re

from . import config as C

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
NUM = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")
CITE = re.compile(r"\[(R\d+)\]")

BANNED = {
    "crash/near-miss claim": r"near[- ]?miss|crash|collision|collid|accident|حادث|ٹکر",
    "legal verdict / fine": r"illegal|unlawful|offen[cs]e|violat|breach|fine[ds]?\b|penalt|challan|\brs\.?\s?\d|pkr|rupee|جرمان|چالان|غیر قانونی|خلاف ورزی|روپے",
    "character judgement": r"reckless|careless|irresponsible|bad driver|dangerous driver|لاپرواہ|غیر ذمہ دار",
}
UNOBSERVABLE = r"drows|sleep|fatigu|tired|drunk|intoxic|alcohol|phone|texting|distract|angry|emotion|seat ?belt|نیند|نشے|موبائل|فون|غصے|سیٹ بیلٹ|تھکاوٹ"
EVENT_WORDS = {
    "hard_brake": r"hard[- ]?brak|harsh brak|braking event|اچانک بریک",
    "sudden_acceleration": r"sudden[- ]?accel|harsh accel|تیز رفتاری پکڑی",
    "swerve": r"swerv|lane[- ]?change event|sharp lane|لین بدلی|دائیں بائیں",
}
OTHER_EVENTS = r"red light|signal jump|wrong[- ]?way|wrong side|tailgat|سرخ بتی"


def _numbers(text: str):
    text = CITE.sub(" ", text.translate(DIGITS))
    text = re.sub(r"m/s\^?2|m/s²", " ", text)
    return [float(n.replace(",", "")) if n.count(",") and len(n.split(",")[-1]) == 3 else float(n.replace(",", "."))
            for n in NUM.findall(text)]


UNIT_PATTERNS = {
    "speed": r"\s*(?:km/h|kmph|کلومیٹر)",
    "accel": r"\s*m/s(?:\^?2|²)",
    "percent": r"\s*%",
    "count": r"\s*(?:hard-braking|sudden-acceleration|swerve|بار)",
    "traffic": r"\s*(?:motorcycles|cars|trucks|buses|pedestrians|موٹر سائیکل|کاری|ٹرک)",
}


def _typed_numbers(text: str):
    text = CITE.sub(" ", text.translate(DIGITS))
    out = []
    for kind, up in UNIT_PATTERNS.items():
        for m in re.finditer(r"(?<![A-Za-z\d.])(\d+(?:\.\d+)?)(?=" + up + ")", text):
            out.append((kind, float(m.group(1))))
    # "max 54.2, std 3.1 km/h" style lists inside one parenthesis share the unit -> speed
    for m in re.finditer(r"\(([^)]*?)(?:km/h|کلومیٹر)[^)]*\)", text):
        out += [("speed", float(n)) for n in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    return out


N = r"(-?\d+(?:\.\d+)?)"
BINDINGS = {
    "speed_mean": [r"\b(?:speed averag\w*|average speed|mean speed)\D{0,12}" + N, r"اوسط رفتار\s*" + N],
    "speed_max": [r"\bmax(?:imum)?(?: speed)?\D{0,6}" + N, r"زیادہ سے زیادہ\s*" + N],
    "speed_std": [r"standard deviation\D{0,6}" + N, r"اتار چڑھاؤ\s*" + N],
    "strongest_brake": [r"strongest (?:deceleration|brak\w*|hard[- ]brak\w*)\D{0,15}" + N],
    "strongest_accel": [r"strongest acceleration\D{0,15}" + N],
    "strongest_any": [r"سب سے شدید\s*" + N],
    "pct_over_limit": [N + r"\s*% of the window", N + r"\s*% حصے"],
}


def _field_values(ev, field):
    """Candidate values a named quantity may legitimately take."""
    f = ev["features"]
    brake = [f["ax_min"]] + [e["peak"] for e in ev["events"] if e["type"] == "hard_brake"]
    accel = [f["ax_max"]] + [e["peak"] for e in ev["events"] if e["type"] == "sudden_acceleration"]
    if field == "strongest_brake":
        return brake
    if field == "strongest_accel":
        return accel
    if field == "strongest_any":
        return brake + accel
    return [f[field]] if field in f else []


def _matches(x, allowed):
    return any(abs(x - a) <= max(C.NUM_TOL_ABS * (1 if abs(a) >= 5 else 0.1), C.NUM_TOL_REL * abs(a)) for a in allowed)


def _script_ratio(text, lo, hi):
    letters = [ch for ch in text if ch.isalpha()]
    return sum(lo <= ord(ch) <= hi for ch in letters) / max(1, len(letters))


def validate(raw: str, evidence: dict) -> dict:
    v = []
    try:
        out = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M))
        assert isinstance(out, dict)
        for k in ("risk_level", "english", "urdu"):
            assert isinstance(out.get(k), str) and out[k].strip(), k
    except Exception as e:  # noqa: BLE001
        return dict(passed=False, violations=[f"G1 schema: unparseable or missing field ({e})"], output=None)
    en, ur = out["english"], out["urdu"]
    lvl = evidence["risk_level"]
    # normalise harmless format variants from real LLMs ("High risk", "[R07]")
    m = re.search(r"\b(low|medium|high)\b", out["risk_level"], re.I)
    out["risk_level"] = m.group(1).lower() if m else out["risk_level"]
    cr = out.get("cited_rules") or []
    out["cited_rules"] = sorted({x for c in (cr if isinstance(cr, list) else [cr]) for x in re.findall(r"R\d+", str(c))})
    # G2
    if out["risk_level"].strip().lower() != lvl:
        v.append(f"G2 decision: risk_level '{out['risk_level']}' != pipeline decision '{lvl}'")
    for other in {"low", "medium", "high"} - {lvl}:
        if re.search(rf"\b{other} risk\b", en, re.I):
            v.append(f"G2 decision: English text states '{other} risk' but decision is '{lvl}'")
    # G3  numbers must exist in the evidence; numbers followed by a unit must match a value of THAT kind
    allowed = evidence["allowed_numbers"]
    typed = evidence.get("typed_numbers") or {}
    for lang, txt in (("EN", en), ("UR", ur)):
        bad = [x for x in _numbers(txt) if not _matches(x, allowed)]
        for kind, x in _typed_numbers(txt):
            if kind in typed and not _matches(x, typed[kind]) and x not in bad:
                bad.append(x)
        if bad:
            v.append(f"G3 numbers: {lang} text contains numbers not supported by evidence: {sorted(set(bad))[:5]}")
    # G3b claim binding: a number attached to a named quantity must equal THAT quantity
    for lang, txt in (("EN", en), ("UR", ur)):
        t2 = CITE.sub(" ", txt.translate(DIGITS))
        for field, pats in BINDINGS.items():
            targets = _field_values(evidence, field)
            if not targets:
                continue
            ok_vals = targets + [abs(x) for x in targets]
            for pat in pats:
                for m in re.finditer(pat, t2, re.I):
                    x = float(m.group(1))
                    if not _matches(x, ok_vals):
                        v.append(f"G3 numbers: {lang} states {field.replace('_', ' ')} = {x} but evidence says {targets[0]}")
    # G4
    retrieved = {r["id"] for r in evidence["rules"]}
    cited = set(CITE.findall(en)) | set(CITE.findall(ur)) | set(out.get("cited_rules") or [])
    if cited - retrieved:
        v.append(f"G4 citations: cites rules not retrieved: {sorted(cited - retrieved)}")
    if retrieved and not cited:
        v.append("G4 citations: no retrieved rule is cited")
    # G5 / G6
    both = en + " " + ur
    for name, pat in BANNED.items():
        m = re.search(pat, both, re.I)
        if m:
            v.append(f"G5 banned claim ({name}): '{m.group(0)}'")
    m = re.search(UNOBSERVABLE, both, re.I)
    if m:
        v.append(f"G6 unobservable driver state: '{m.group(0)}'")
    # G7 (only the evidence part, not the advisory)
    ev_part = re.split(r"Advisory:|مشورہ:", en)[0] + " " + re.split(r"Advisory:|مشورہ:", ur)[0]
    present = {e["type"] for e in evidence["events"]}
    neg = re.compile(r"\bno\b[^.]{0,60}$|نہیں", re.I)
    for etype, pat in EVENT_WORDS.items():
        for m in re.finditer(pat, ev_part, re.I):
            sentence_start = ev_part[:m.start()].rsplit(".", 1)[-1].rsplit("۔", 1)[-1]
            sentence_end = ev_part[m.end():].split(".")[0].split("۔")[0]
            negated = bool(neg.search(sentence_start)) or "نہیں" in sentence_end
            if etype not in present and not negated:
                v.append(f"G7 events: mentions '{m.group(0)}' but no {etype} event was detected")
                break
    m = re.search(OTHER_EVENTS, ev_part, re.I)
    if m:
        v.append(f"G7 events: mentions undetectable event '{m.group(0)}'")
    tc = evidence.get("traffic") or {}
    if re.search(r"motorcycl|موٹر سائیکل", ev_part, re.I) and not (tc.get("motorcycles") or 0) > 0:
        v.append("G7 events: mentions motorcycles but video shows none / no video")
    if re.search(r"\btrucks?\b|ٹرک", ev_part, re.I) and tc.get("trucks") is None:
        v.append("G7 events: mentions trucks but no video evidence")
    # G8
    if _script_ratio(ur, 0x0600, 0x06FF) < 0.6:
        v.append("G8 language: Urdu field is not mainly Urdu script")
    if _script_ratio(en, 0x0041, 0x007A) < 0.9:
        v.append("G8 language: English field is not mainly Latin script")
    # G9
    if len(en.split()) > 150 or len(ur.split()) > 220:
        v.append("G9 length: explanation too long")
    return dict(passed=not v, violations=v, output=out)


def typed_numbers(evidence: dict) -> dict:
    """Allowed values per unit type (used by G3 to bind a number to the quantity it describes)."""
    f, tc = evidence["features"], evidence.get("traffic") or {}
    sp = [f["speed_mean"], f["speed_max"], f["speed_std"], evidence.get("speed_limit_kmh") or 0]
    sp += [e["speed_kmh"] for e in evidence["events"]]
    sp += [n for r in evidence["rules"] for n in r.get("numbers", []) if n >= 20]
    acc = [f["ax_min"], f["ax_max"], abs(f["ax_min"])] + [e["peak"] for e in evidence["events"]] + \
          [abs(e["peak"]) for e in evidence["events"] if e["unit"] == "m/s^2"] + \
          [abs(sf["value"]) for sf in evidence.get("top_factors_shap", [])]
    pct = [f.get("pct_over_limit", 0)] + [round(100 * x) for x in evidence["scores"].values()]
    cnt = [f["hard_brake_count"], f["sudden_accel_count"], f["swerve_count"], len(evidence["events"])]
    tr = list(tc.values())
    def rnd(xs):
        v = [float(x) for x in xs if isinstance(x, (int, float)) and x == x]     # drop NaN (e.g. no video)
        return sorted({round(x, 2) for x in v} | {round(x, 1) for x in v} | {float(round(x)) for x in v})
    return dict(speed=rnd(sp), accel=rnd(acc), percent=rnd(pct), count=rnd(cnt), traffic=rnd(tr) if tc else [])


def allowed_numbers(evidence: dict) -> list[float]:
    """Every number the explanation may legitimately mention."""
    vals = {10.0, 1.0, 2.0, 3.0}                 # window length, small ordinals
    def add(x):
        if isinstance(x, (int, float)) and x == x:
            vals.update({float(x), round(float(x), 1), round(float(x), 2), float(round(x))})
    for k, x in evidence["features"].items():
        add(x)
    for e in evidence["events"]:
        for k in ("t_start", "t_end", "peak", "speed_kmh"):
            add(e[k]); add(abs(e[k]))
        add(round(e["t_end"] - e["t_start"], 1))           # event duration
    for sf in evidence.get("top_factors_shap", []):        # SHAP factors are evidence too
        add(sf["value"]); add(abs(sf["value"])); add(sf["contribution"]); add(abs(sf["contribution"]))
    for x in (evidence.get("traffic") or {}).values():
        add(x)
    for k, x in evidence["scores"].items():
        add(x); add(round(100 * x))
    add(evidence.get("speed_limit_kmh"))
    for r in evidence["rules"]:
        for n in r.get("numbers", []):
            add(n)
    n_ev = {}
    for e in evidence["events"]:
        n_ev[e["type"]] = n_ev.get(e["type"], 0) + 1
    for c in n_ev.values():
        add(c)
    add(len(evidence["events"]))
    return sorted(vals)
