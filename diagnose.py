"""Root-cause diagnosis: a transparent rule-based baseline and an LLM diagnoser.
The LLM answer is validated in code; anything outside the fault catalog becomes 'unknown'."""
import json
import os
import re

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CATALOG = {
    "motor_stall": "Motor current far above what the RPM explains, RPM collapses toward zero, small battery dip. Mechanical jam or blocked wheel.",
    "battery_sag": "Battery voltage drops sharply while motor current and RPM stay consistent. Weak or damaged cell, loose battery connector.",
    "overheat": "Temperature climbs steadily well above its healthy level. Blocked cooling, sustained overload.",
    "sensor_drift": "RPM reading drifts away from motor current (current stays normal, reported RPM becomes wrong). Encoder fault or loose encoder wiring.",
    "bearing_wear": "Vibration level rises gradually while other channels stay near normal. Worn or dry bearing.",
}


def rule_based(incident):
    z = incident["channels_peak_z"]
    resid = z.get("current_rpm_residual", 0)
    if resid > 0 and incident["mean_rpm"] < 500:
        return _result("motor_stall", 0.8, "current high vs RPM and RPM collapsed", "rule")
    if z.get("temp_c", 0) > 0:
        return _result("overheat", 0.8, "temperature far above healthy level", "rule")
    if z.get("vibration", 0) > 0:
        return _result("bearing_wear", 0.8, "vibration far above healthy level", "rule")
    if z.get("battery_v", 0) < 0:
        return _result("battery_sag", 0.8, "battery voltage far below healthy level", "rule")
    if resid < 0:
        return _result("sensor_drift", 0.7, "RPM reading inconsistent with motor current", "rule")
    return _result("unknown", 0.1, "no known signature matched", "rule")


def _result(fault, confidence, reasoning, source, action=""):
    return {"fault": fault, "confidence": confidence, "reasoning": reasoning, "action": action, "source": source}


PROMPT = """You are a robotics maintenance engineer. Diagnose the incident from telemetry evidence.
Known fault types and their signatures:
{catalog}

Incident evidence (z-scores are deviations from this robot's healthy baseline; negative = below):
{incident}

Reply with ONLY JSON: {{"fault":"<one of the fault types or unknown>","confidence":<0..1>,"reasoning":"<max 2 sentences using the numbers>","action":"<one concrete maintenance action>"}}"""


def build_prompt(incident):
    cat = "\n".join(f"- {k}: {v}" for k, v in CATALOG.items())
    return PROMPT.format(catalog=cat, incident=json.dumps(incident))


def validate(raw, source):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    try:
        d = json.loads(raw)
        fault = d.get("fault")
        conf = float(d.get("confidence", 0))
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        return _result("unknown", 0.0, "model output was not valid JSON", source)
    if fault not in CATALOG:
        fault = "unknown"
    conf = min(max(conf, 0.0), 1.0)
    return _result(fault, conf, str(d.get("reasoning", ""))[:300], source, str(d.get("action", ""))[:200])


def _ask_gemini(prompt):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0))
    return r.text


def _ask_ollama(prompt):
    import ollama
    r = ollama.chat(model=os.getenv("LOCAL_MODEL", "llama3.2:1b"),
                    messages=[{"role": "user", "content": prompt}], format="json",
                    options={"temperature": 0})
    return r["message"]["content"]


def llm(incident, provider="gemini", ask=None):
    """Diagnose with an LLM; falls back to the rule-based result if the call fails."""
    ask = ask or (_ask_gemini if provider == "gemini" else _ask_ollama)
    try:
        return validate(ask(build_prompt(incident)), f"llm:{provider}")
    except Exception as e:
        res = rule_based(incident)
        res["reasoning"] += f" (LLM unavailable: {type(e).__name__})"
        res["source"] = "rule-fallback"
        return res