"""python train.py [--data your.csv] [--force]  -> trains model, prints evaluation, saves models/ and results/."""
import argparse, json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from synth_data import generate
from triage import TriageSystem
from evaluate import evaluate, show

# If the organisers' CSV uses different column names, map them here: {"their_name": "our_name"}
COLUMN_MAP = {}
MODEL, METRICS = "models/system.joblib", "results/metrics.json"

def run(data="data/intake_synthetic.csv", force=False):
    if not force and os.path.exists(MODEL) and os.path.exists(METRICS):
        try: return TriageSystem.load(MODEL)
        except Exception as e: print("Saved model could not be loaded (library versions differ?) - retraining:", e)
    os.makedirs("data", exist_ok=True); os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)
    if not os.path.exists(data): generate().to_csv(data, index=False); print("Generated synthetic data ->", data)
    df = pd.read_csv(data).rename(columns=COLUMN_MAP)
    train, test = train_test_split(df, test_size=.2, random_state=42, stratify=df["true_level"])
    print(f"Training on {len(train)} rows, testing on {len(test)} ...")
    system = TriageSystem().fit(train); rows = evaluate(system, test); show(rows)
    lat = [system.predict_one(r)["latency_ms"] for r in test.head(30).to_dict("records")]
    json.dump({"data": data, "n_train": len(train), "n_test": len(test), "median_latency_ms": float(np.median(lat)), "results": rows}, open(METRICS, "w"), indent=2)
    system.save(MODEL); print(f"\nMedian single-patient latency: {np.median(lat):.0f} ms\nSaved {MODEL}, {METRICS}"); return system

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/intake_synthetic.csv"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); run(a.data, a.force or a.data != "data/intake_synthetic.csv")
