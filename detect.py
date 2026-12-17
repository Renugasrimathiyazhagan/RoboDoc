"""Calibrate on a healthy window, then flag deviations as incidents with evidence."""
import numpy as np
import pandas as pd

CHANNELS = ["battery_v", "temp_c", "vibration", "current_rpm_residual"]


class Detector:
    def __init__(self, calib_s=120, z_thresh=5.0, min_len=4, merge_gap=6):
        self.calib_s, self.z_thresh, self.min_len, self.merge_gap = calib_s, z_thresh, min_len, merge_gap
        self.stats = {}
        self.coef = (0.0, 0.0)

    def _features(self, df):
        a, b = self.coef
        out = pd.DataFrame({"t": df["t"].values})
        out["battery_v"] = df["battery_v"].values
        out["temp_c"] = df["temp_c"].values
        out["vibration"] = df["vibration"].values
        out["current_rpm_residual"] = df["motor_current_a"].values - (a * df["motor_rpm"].values + b)
        return out

    def fit(self, df):
        healthy = df[df["t"] < self.calib_s]
        self.coef = tuple(np.polyfit(healthy["motor_rpm"], healthy["motor_current_a"], 1))
        feats = self._features(healthy)
        for c in CHANNELS:
            self.stats[c] = (float(feats[c].mean()), max(float(feats[c].std()), 1e-3))
        return self

    def zscores(self, df):
        feats = self._features(df)
        z = pd.DataFrame({"t": feats["t"]})
        for c in CHANNELS:
            mu, sd = self.stats[c]
            z[c] = (feats[c] - mu) / sd
        return z

    def incidents(self, df):
        z = self.zscores(df)
        flagged = (z[CHANNELS].abs() > self.z_thresh).any(axis=1).values
        idx = np.where(flagged)[0]
        runs, start, prev = [], None, None
        for i in idx:
            if start is None:
                start = prev = i
            elif i - prev <= self.merge_gap:
                prev = i
            else:
                runs.append((start, prev))
                start = prev = i
        if start is not None:
            runs.append((start, prev))

        out = []
        for s, e in runs:
            if e - s + 1 < self.min_len:
                continue
            seg_z, seg = z.iloc[s:e + 1], df.iloc[s:e + 1]
            channels = {}
            for c in CHANNELS:
                col = seg_z[c]
                peak = float(col.iloc[col.abs().values.argmax()])
                if abs(peak) > self.z_thresh:
                    channels[c] = round(peak, 1)
            out.append({
                "start": int(df["t"].iloc[s]), "end": int(df["t"].iloc[e]),
                "duration_s": int(e - s + 1),
                "channels_peak_z": channels,
                "mean_rpm": round(float(seg["motor_rpm"].mean()), 1),
                "mean_current_a": round(float(seg["motor_current_a"].mean()), 2),
                "mean_battery_v": round(float(seg["battery_v"].mean()), 2),
                "mean_temp_c": round(float(seg["temp_c"].mean()), 1),
                "mean_vibration": round(float(seg["vibration"].mean()), 3),
                "healthy_baseline": {c: round(self.stats[c][0], 3) for c in CHANNELS},
            })
        return out