"""Synthetic robot telemetry with injected, labelled faults (ground truth for evaluation)."""
import numpy as np
import pandas as pd

FAULTS = ["motor_stall", "battery_sag", "overheat", "sensor_drift", "bearing_wear"]
DURATIONS = {"motor_stall": 25, "battery_sag": 30, "overheat": 60, "sensor_drift": 60, "bearing_wear": 60}
SLOT_STARTS = [260, 480, 700]


def generate(seed=0, duration=900, faults="random"):
    """Return (DataFrame, events). One row per second.

    faults: "random" (3 random faults), [] (healthy robot) or an explicit list (max 3).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(duration)
    rpm_true = 2000 + 800 * np.sin(2 * np.pi * t / 120) + rng.normal(0, 20, duration)
    current = 0.0008 * rpm_true + 0.3 + rng.normal(0, 0.03, duration)
    battery = 12.4 - 0.05 * current + rng.normal(0, 0.02, duration)
    temp = 40 + 2 * (current - 1.5) + rng.normal(0, 0.2, duration)
    vib = 0.2 + rng.normal(0, 0.015, duration)
    rpm = rpm_true + rng.normal(0, 15, duration)
    label = np.array(["none"] * duration, dtype=object)

    if faults == "random":
        faults = [str(f) for f in rng.choice(FAULTS, size=3, replace=False)]
    events = []
    for slot, name in zip(SLOT_STARTS, faults):
        s = slot + int(rng.integers(0, 40))
        e = s + DURATIONS[name]
        n = e - s
        if name == "motor_stall":
            current[s:e] *= 3.0
            rpm[s:e] = rng.uniform(40, 80, n)
            battery[s:e] -= 0.15
        elif name == "battery_sag":
            battery[s:e] -= 1.8
        elif name == "overheat":
            temp[s:e] += np.linspace(0, 45, n)
        elif name == "sensor_drift":
            rpm[s:e] += 12.0 * np.arange(n)
        elif name == "bearing_wear":
            vib[s:e] += np.linspace(0, 0.5, n)
        label[s:e] = name
        events.append({"fault": name, "start": s, "end": e})

    df = pd.DataFrame({"t": t, "battery_v": battery, "motor_current_a": current,
                       "motor_rpm": rpm, "temp_c": temp, "vibration": vib, "fault": label})
    return df, events