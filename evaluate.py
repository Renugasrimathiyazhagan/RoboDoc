"""Score detection and diagnosis against the injected ground truth."""
import detect
import diagnose
import telemetry


def overlaps(a_start, a_end, b_start, b_end):
    return a_start <= b_end and b_start <= a_end


def run_one(seed, methods):
    df, events = telemetry.generate(seed)
    det = detect.Detector().fit(df)
    incidents = det.incidents(df)
    detected = true_pos_inc = 0
    diag_ok = {m: 0 for m in methods}
    diag_n = 0
    for ev in events:
        match = [i for i in incidents if overlaps(i["start"], i["end"], ev["start"], ev["end"])]
        if match:
            detected += 1
            diag_n += 1
            for name, fn in methods.items():
                diag_ok[name] += int(fn(match[0])["fault"] == ev["fault"])
    for i in incidents:
        true_pos_inc += int(any(overlaps(i["start"], i["end"], e["start"], e["end"]) for e in events))
    return {"events": len(events), "detected": detected, "incidents": len(incidents),
            "true_incidents": true_pos_inc, "diag_n": diag_n, "diag_ok": diag_ok}


def evaluate(seeds, methods):
    tot = {"events": 0, "detected": 0, "incidents": 0, "true_incidents": 0, "diag_n": 0,
           "diag_ok": {m: 0 for m in methods}}
    for s in seeds:
        r = run_one(s, methods)
        for k in ("events", "detected", "incidents", "true_incidents", "diag_n"):
            tot[k] += r[k]
        for m in methods:
            tot["diag_ok"][m] += r["diag_ok"][m]
    summary = {
        "runs": len(list(seeds)),
        "detection_recall": tot["detected"] / max(tot["events"], 1),
        "detection_precision": tot["true_incidents"] / max(tot["incidents"], 1),
        "diagnosis_accuracy": {m: tot["diag_ok"][m] / max(tot["diag_n"], 1) for m in methods},
    }
    return summary