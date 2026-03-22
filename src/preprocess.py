"""
preprocess.py — Load, clean, and feature-engineer cybersecurity logs
"""
import pandas as pd
import numpy as np

FEATURE_COLS = [
    "failed_logins_last_hour",
    "unique_src_ips_last_hour",
    "bytes_transferred",
    "hour",
    "is_night",
    "is_weekend",
    "is_external_ip",
    "event_login",
    "event_file_access",
    "event_privilege_escalation",
    "event_data_export",
    "event_config_change",
    "status_failed",
]

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "event_type"])
    df["status"]     = df["status"].str.lower().str.strip()
    df["event_type"] = df["event_type"].str.lower().str.strip()
    df["bytes_transferred"] = df["bytes_transferred"].fillna(0).clip(lower=0)
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"]       = df["timestamp"].dt.hour
    df["is_night"]   = (df["hour"].between(0, 5) | df["hour"].between(22, 23)).astype(int)
    df["is_weekend"] = df["timestamp"].dt.dayofweek.isin([5, 6]).astype(int)
    df["is_external_ip"] = (~df["src_ip"].str.startswith("192.168.")).astype(int)

    for ev in ["login","file_access","privilege_escalation","data_export","config_change"]:
        df[f"event_{ev}"] = (df["event_type"] == ev).astype(int)

    df["status_failed"] = (df["status"] == "failed").astype(int)
    return df

def get_X_y(df: pd.DataFrame):
    X = df[FEATURE_COLS].values.astype(float)
    y = df["label"].values.astype(int)
    return X, y
