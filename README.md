# RoboDoc: AI maintenance engineer for robot telemetry

RoboDoc reads robot sensor logs (battery, motor current, RPM, temperature, vibration), detects incidents, and diagnoses the **root cause** with evidence and a suggested maintenance action. It is scored against injected ground-truth faults, so accuracy is measured, not claimed.

```
telemetry --> calibrate on healthy window --> z-score + cross-channel residual --> incidents
          --> diagnose: rule-based baseline  |  LLM (Gemini or local Ollama)
          --> validate against fault catalog --> report.md + plot
```

## Why it is interesting

- **Physics-aware detection.** Motor current should follow RPM. The residual `current - (a*rpm + b)` catches faults raw thresholds miss: a positive residual with collapsed RPM means a stall; a negative residual means the RPM sensor is drifting.
- **Honest evaluation.** `telemetry.py` injects 5 labelled fault types, so `evaluate.py` reports detection precision/recall and diagnosis accuracy for the rule-based baseline and for the LLM, side by side.
- **LLM output is untrusted.** Answers outside the fault catalog become `unknown`, confidence is clamped, and if the LLM is unreachable the system falls back to the rule-based diagnosis.
- **Runs locally or in the cloud**: `--llm ollama` keeps all robot data on-device.

## Fault catalog

`motor_stall`, `battery_sag`, `overheat`, `sensor_drift`, `bearing_wear`. Each has a signature the LLM prompt describes.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY (only for --llm gemini)
```

## Usage

```bash
python robodoc.py demo --seed 1                 # detect + diagnose, writes report.md and assets/demo.png
python robodoc.py demo --seed 1 --llm gemini    # LLM diagnosis with reasoning and actions
python robodoc.py demo --seed 1 --llm ollama    # fully local
python robodoc.py eval --seeds 30 --llm gemini  # compare rule-based vs LLM
pytest -q
```

## Results

Run `python robodoc.py eval --seeds 30` and paste your numbers here. On the synthetic data the detector and the rule baseline score 1.00; the LLM comparison is the interesting row.

| Method | Detection recall | Detection precision | Diagnosis accuracy |
|---|---|---|---|
| rule-based | _fill in_ | _fill in_ | _fill in_ |
| LLM | same detector | same detector | _fill in_ |

![demo](assets/demo.png)

## Limitations and next steps

- Data is synthetic; the next step is real telemetry from an ESP32/ROS robot (CSV in the same columns works with `Detector`).
- Calibration assumes a healthy first 120 s; per-operating-mode baselines would be more robust.
- Faults are injected one at a time; overlapping faults need multi-label diagnosis.