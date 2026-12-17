import json

import detect
import diagnose
import evaluate
import telemetry


def test_generation_is_deterministic_and_events_do_not_overlap():
    df1, ev1 = telemetry.generate(5)
    df2, ev2 = telemetry.generate(5)
    assert ev1 == ev2 and df1.equals(df2)
    for a, b in zip(ev1, ev1[1:]):
        assert a["end"] < b["start"]


def test_healthy_robot_has_no_incidents():
    for seed in range(10):
        df, _ = telemetry.generate(seed, faults=[])
        assert detect.Detector().fit(df).incidents(df) == []


def test_detection_recall_and_precision():
    s = evaluate.evaluate(range(15), {"rule": diagnose.rule_based})
    assert s["detection_recall"] >= 0.9
    assert s["detection_precision"] >= 0.9


def test_rule_based_diagnosis_accuracy():
    s = evaluate.evaluate(range(15), {"rule": diagnose.rule_based})
    assert s["diagnosis_accuracy"]["rule"] >= 0.85


def test_llm_answer_outside_catalog_becomes_unknown():
    raw = json.dumps({"fault": "alien_attack", "confidence": 5, "reasoning": "x", "action": "y"})
    r = diagnose.validate(raw, "llm:test")
    assert r["fault"] == "unknown" and r["confidence"] == 1.0


def test_bad_json_becomes_unknown():
    assert diagnose.validate("not json", "llm:test")["fault"] == "unknown"


def test_llm_failure_falls_back_to_rules():
    df, events = telemetry.generate(2)
    inc = detect.Detector().fit(df).incidents(df)[0]

    def boom(prompt):
        raise ConnectionError("offline")

    r = diagnose.llm(inc, ask=boom)
    assert r["source"] == "rule-fallback" and r["fault"] in diagnose.CATALOG