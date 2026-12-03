"""Cost-weighted evaluation: asymmetric safety cost, emergency recall (reported separately), abstention."""
import json, numpy as np
from triage import C, ABSTAIN_COST

def score(df, res, label):
    t = df["true_level"].astype(int).values; em = df["is_emergency"].astype(int).values == 1
    f = res["final_level"]; ab = res["abstained"].values
    cost = np.array([ABSTAIN_COST if a else C[ti - 1, int(fi) - 1] for ti, fi, a in zip(t, f, ab)])
    fl = np.array([0 if a else int(x) for x, a in zip(f, ab)])
    caught = (ab | (fl <= 2))[em]; strict = ((~ab) & (fl == 1))[em]; no_credit = ((~ab) & (fl <= 2))[em]
    return {"system": label, "accuracy": round(float(((fl == t) & ~ab).mean()), 4), "cost_per_patient": round(float(cost.mean()), 4),
            "emergency_recall": round(float(caught.mean()), 4), "emergency_recall_no_abstain_credit": round(float(no_credit.mean()), 4),
            "emergency_recall_strict_level1": round(float(strict.mean()), 4),
            "emergencies_missed": int((~caught).sum()), "n_emergencies": int(em.sum()),
            "abstain_rate": round(float(ab.mean()), 4)}

def evaluate(system, test):
    rows = []
    fcfs = np.full(len(test), 3); t = test["true_level"].astype(int).values
    em = test["is_emergency"].values == 1
    rows.append({"system": "First-come-first-served (no triage)", "accuracy": round(float((fcfs == t).mean()), 4),
                 "cost_per_patient": round(float(np.mean([C[a - 1, 2] for a in t])), 4), "emergency_recall": 0.0,
                 "emergency_recall_no_abstain_credit": 0.0, "emergency_recall_strict_level1": 0.0,
                 "emergencies_missed": int(em.sum()), "n_emergencies": int(em.sum()), "abstain_rate": 0.0})
    rows.append(score(test, system.predict_df(test, use_rules=False, cost_aware=False), "Plain-accuracy model (argmax)"))
    rows.append(score(test, system.predict_df(test, use_rules=False, cost_aware=True), "Cost-aware model + abstain"))
    rows.append(score(test, system.predict_df(test, use_rules=True, cost_aware=True), "Full Zeon Triage (rules + cost-aware + abstain)"))
    return rows

def show(rows):
    print(f"\n{'System':52s} {'Acc':>6s} {'Cost/pt':>8s} {'EmergRecall':>12s} {'Missed':>7s} {'Abstain':>8s}")
    for r in rows:
        print(f"{r['system']:52s} {r['accuracy']:6.3f} {r['cost_per_patient']:8.3f} {r['emergency_recall']:12.3f} "
              f"{r['emergencies_missed']:3d}/{r['n_emergencies']:<3d} {r['abstain_rate']:8.3f}")
