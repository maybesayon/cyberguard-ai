"""
run_pipeline.py — One-command pipeline runner.
Generates data → trains models → prints summary → launches dashboard.
Usage:  python run_pipeline.py
"""
import os, sys, subprocess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

print("=" * 60)
print("  CyberGuard AI — Full Pipeline")
print("=" * 60)

print("\n[1/3] Generating synthetic logs…")
from generate_data import generate_logs
os.makedirs("data", exist_ok=True)
df = generate_logs()
df.to_csv("data/logs.csv", index=False)
print(f"      {len(df)} log records saved to data/logs.csv")
print(f"      Normal: {(df['label']==0).sum()}  |  Suspicious: {(df['label']==1).sum()}")

print("\n[2/3] Training models…")
from train import train
metrics = train()

print("\n[3/3] Results summary:")
print(f"      RF  accuracy : {metrics['rf']['accuracy']*100:.1f}%")
print(f"      NN  accuracy : {metrics['tf']['accuracy']*100:.1f}%")
print(f"      ROC-AUC      : {metrics['tf']['roc_auc']:.3f}")
print(f"      Improvement  : {metrics['improvement_pct']:+.1f}% vs baseline")

print("\n" + "=" * 60)
print("  Pipeline complete! Launch the dashboard with:")
print("  streamlit run app/dashboard.py")
print("=" * 60)
