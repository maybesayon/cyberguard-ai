"""
detect.py — Load trained models and score new log events.
Provides threat scoring + rule-based explanations + MITRE mapping.
"""
import os, pickle, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import engineer_features, FEATURE_COLS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

_scaler   = None
_nn_model = None
_rf_model = None


def _load_models():
    global _scaler, _nn_model, _rf_model
    if _scaler is None:
        with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
            _scaler = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "rf_model.pkl"), "rb") as f:
            _rf_model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, "nn_model.pkl"), "rb") as f:
            _nn_model = pickle.load(f)


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add risk_score, is_suspicious, risk_level columns."""
    _load_models()
    df = engineer_features(df.copy())
    X        = df[FEATURE_COLS].values.astype(float)
    X_scaled = _scaler.transform(X)
    probs    = _nn_model.predict_proba(X_scaled)[:, 1]

    df["risk_score"]    = (probs * 100).round(1)
    df["is_suspicious"] = (probs > 0.5).astype(int)
    df["risk_level"]    = pd.cut(
        probs, bins=[0, .3, .6, .8, 1.0],
        labels=["Low", "Medium", "High", "Critical"],
        include_lowest=True
    )
    return df


# ── Explanation rules ─────────────────────────────────────────────────────────
THREAT_RULES = [
    (lambda r: r.get("failed_logins_last_hour", 0) >= 5,
     "Brute-force pattern: {failed_logins_last_hour} failed logins in the past hour"),
    (lambda r: r.get("failed_logins_last_hour", 0) in (3, 4),
     "Elevated failed logins: {failed_logins_last_hour} failed attempts"),
    (lambda r: r.get("is_night", 0) == 1,
     "Off-hours access at {hour}:00 (outside 06:00–22:00 window)"),
    (lambda r: r.get("unique_src_ips_last_hour", 1) >= 3,
     "Multiple source IPs: {unique_src_ips_last_hour} distinct IPs this hour"),
    (lambda r: r.get("is_external_ip", 0) == 1,
     "External IP origin — not on internal network"),
    (lambda r: r.get("event_privilege_escalation", 0) == 1,
     "Privilege escalation event detected"),
    (lambda r: r.get("event_data_export", 0) == 1 and r.get("bytes_transferred", 0) > 20000,
     "Large data export: {bytes_transferred:,} bytes transferred"),
    (lambda r: r.get("event_config_change", 0) == 1,
     "System configuration change event"),
    (lambda r: r.get("is_weekend", 0) == 1,
     "Activity detected on weekend"),
]

def explain_event(row: dict) -> list:
    """Return human-readable reason strings for why an event was flagged."""
    reasons = []
    for condition, template in THREAT_RULES:
        try:
            if condition(row):
                reasons.append(template.format(**{k: v for k, v in row.items() if isinstance(v, (int, float, str))}))
        except Exception:
            pass
    return reasons if reasons else ["Anomalous pattern matched neural network risk indicators"]


MITRE_MAP = {
    "privilege_escalation": ("TA0004", "Privilege Escalation", "T1078 — Valid Accounts"),
    "data_export":          ("TA0010", "Exfiltration",         "T1041 — Exfiltration Over C2 Channel"),
    "config_change":        ("TA0003", "Persistence",          "T1543 — Create/Modify System Process"),
    "login":                ("TA0001", "Initial Access",       "T1078 — Valid Accounts"),
    "file_access":          ("TA0009", "Collection",           "T1005 — Data from Local System"),
}

def get_mitre(event_type: str) -> dict:
    et = str(event_type).lower().strip()
    if et in MITRE_MAP:
        tid, tac, tech = MITRE_MAP[et]
        return {"tactic_id": tid, "tactic": tac, "technique": tech}
    return {}
