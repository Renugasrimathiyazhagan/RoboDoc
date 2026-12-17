"""RoboDoc CLI: python robodoc.py demo | eval"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import detect
import diagnose
import evaluate
import telemetry


def diagnoser(name):
    if name == "none":
        return None
    return lambda inc: diagnose.llm(inc, provider=name)


def plot(df, incidents, events, path):
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    for ax, col in zip(axes, ["battery_v", "temp_c", "vibration", "motor_current_a"]):
        ax.plot(df["t"], df[col], lw=0.8)
        ax.set_ylabel(col)
        for i in incidents:
            ax.axvspan(i["start"], i["end"], color="red", alpha=0.2)
    axes[-1].set_xlabel("time (s)   red = detected incident")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=130)


def cmd_demo(a):
    df, events = telemetry.generate(a.seed)
    det = detect.Detector().fit(df)
    incidents = det.incidents(df)
    llm_fn = diagnoser(a.llm)
    lines = ["# RoboDoc incident report", ""]
    print(f"Injected faults (ground truth): {events}\n")
    for n, inc in enumerate(incidents, 1):
        rb = diagnose.rule_based(inc)
        res = llm_fn(inc) if llm_fn else rb
        print(f"Incident {n}: t={inc['start']}-{inc['end']}s  signals={inc['channels_peak_z']}")
        print(f"   diagnosis: {res['fault']} ({res['confidence']:.2f}) via {res['source']}")
        print(f"   why: {res['reasoning']}\n   action: {res['action'] or '-'}\n")
        lines += [f"## Incident {n}: {res['fault']}  (t={inc['start']}-{inc['end']}s)",
                  f"- Signals (peak z): {inc['channels_peak_z']}",
                  f"- Confidence: {res['confidence']:.2f} ({res['source']})",
                  f"- Reasoning: {res['reasoning']}", f"- Action: {res['action'] or '-'}", ""]
    with open("report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    plot(df, incidents, events, os.path.join("assets", "demo.png"))
    print("Wrote report.md and assets/demo.png")


def cmd_eval(a):
    methods = {"rule_based": diagnose.rule_based}
    if a.llm != "none":
        methods[f"llm_{a.llm}"] = diagnoser(a.llm)
    summary = evaluate.evaluate(range(a.seeds), methods)
    print(json.dumps(summary, indent=2))
    with open("eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    p = argparse.ArgumentParser(description="RoboDoc")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--llm", choices=["none", "gemini", "ollama"], default="none")
    d.set_defaults(fn=cmd_demo)
    e = sub.add_parser("eval")
    e.add_argument("--seeds", type=int, default=20)
    e.add_argument("--llm", choices=["none", "gemini", "ollama"], default="none")
    e.set_defaults(fn=cmd_eval)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()