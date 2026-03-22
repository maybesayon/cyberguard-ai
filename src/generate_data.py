"""
generate_data.py — Synthetic cybersecurity log generator
Run: python src/generate_data.py
Outputs: data/logs.csv
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random, os

def generate_logs(n_normal=800, n_suspicious=200, seed=42):
    np.random.seed(seed)
    random.seed(seed)
    records = []

    usernames   = ["jsmith","alee","mwilson","tgomez","kpatel","rchen","lwang","dkaur","fbrown","onieto"]
    devices     = ["WIN-LAPTOP-01","MACBOOK-DEV","LINUX-SERVER","WIN-DESKTOP-04","REMOTE-VPN"]
    event_types = ["login","file_access","privilege_escalation","data_export","config_change"]
    internal_ips = [f"192.168.1.{i}" for i in range(10, 50)]
    external_ips = [
        f"{random.randint(1,223)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        for _ in range(30)
    ]
    base_time = datetime(2026, 1, 1, 8, 0, 0)

    for _ in range(n_normal):
        ts     = base_time + timedelta(days=random.randint(0,89), hours=random.randint(8,18), minutes=random.randint(0,59))
        status = "success" if random.random() > 0.1 else "failed"
        bytes_tx = int(np.random.normal(5000, 1500))
        records.append({
            "timestamp": ts, "username": random.choice(usernames),
            "src_ip": random.choice(internal_ips), "dst_ip": random.choice(internal_ips),
            "event_type": random.choice(["login","file_access"]), "status": status,
            "bytes_transferred": max(100, bytes_tx), "device": random.choice(devices),
            "failed_logins_last_hour": 0 if status=="success" else 1,
            "unique_src_ips_last_hour": 1, "label": 0,
        })

    for _ in range(n_suspicious):
        ts     = base_time + timedelta(days=random.randint(0,89), hours=random.choice([0,1,2,3,4,22,23]), minutes=random.randint(0,59))
        status = random.choice(["failed","failed","failed","success"])
        event  = random.choice(event_types)
        bytes_tx = int(np.random.normal(50000,20000)) if event=="data_export" else int(np.random.normal(5000,1500))
        records.append({
            "timestamp": ts, "username": random.choice(usernames),
            "src_ip": random.choice(external_ips), "dst_ip": random.choice(internal_ips),
            "event_type": event, "status": status,
            "bytes_transferred": max(100, bytes_tx), "device": random.choice(devices),
            "failed_logins_last_hour": random.randint(3, 12),
            "unique_src_ips_last_hour": random.randint(2, 8), "label": 1,
        })

    return pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    df = generate_logs()
    out = os.path.join(os.path.dirname(__file__), "..", "data", "logs.csv")
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} records => {out}")
    print(df["label"].value_counts())
