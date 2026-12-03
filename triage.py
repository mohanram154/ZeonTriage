"""Zeon Triage core: vitals cleaner -> hard-rule escalation -> cost-aware LightGBM -> abstain."""
import re, time, joblib, numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb

# ---------- asymmetric safety cost (the core requirement) ----------
ABSTAIN_COST = 1.0                                   # cost of "send to nurse now" = one level of over-triage
UNDER_W = {1: 20.0, 2: 10.0, 3: 4.0, 4: 2.0, 5: 1.0}  # per-level cost of UNDER-triage, by true level
def cost_matrix():
    """C[true-1, pred-1]. Over-triage costs 1/level; under-triaging a true Level-1 costs 20/level."""
    C = np.zeros((5, 5))
    for t in range(1, 6):
        for k in range(1, 6):
            C[t - 1, k - 1] = (t - k) if k < t else (k - t) * UNDER_W[t] if k > t else 0
    return C
C = cost_matrix()

# ---------- hard-coded escalation rules (shown to the nurse) ----------
RULE_TABLE = [
    ("SpO2 < 90 %", 1), ("Systolic BP < 90 mmHg", 1), ("Pulse > 150 or < 40 /min", 1),
    ("Pulse > 130 /min", 2), ("Temperature > 40.0 C", 2), ("Red-flag symptom in complaint", 2)]
RED_FLAGS = {
    "chest pain": ["chest pain", "seene mein dard", "seene me dard", "nenju vali", "heart pain"],
    "breathing difficulty": ["cannot breathe", "can't breathe", "saans nahi", "saans lene", "moochu thinaral", "breathless", "lips blue"],
    "stroke signs": ["face drooping", "slurred", "muh tedha", "pesa mudiyala", "weakness one side"],
    "severe bleeding": ["heavy bleeding", "bahut khoon", "khoon beh", "ratham niraya", "bleeding from head"],
    "confusion / fits": ["unconscious", "behoshi", "mayakkam", "not responding", "confused", "fits", "seizure"],
    "pregnancy bleeding": ["pregnant and bleeding", "garbhavati", "karpam ratham"],
}
FLAG_NAMES = list(RED_FLAGS)
def red_flags(text):
    t = re.sub(r"\s+", " ", str(text).lower())
    return [n for n, kws in RED_FLAGS.items() if any(k in t for k in kws)]

# ---------- vitals cleaner ----------
def _num(x):
    try:
        v = float(x); return None if np.isnan(v) else v
    except (TypeError, ValueError): return None

def clean_vitals(r):
    """Impossible values (BP 0, temp 96 C) become missing; temp that looks like Fahrenheit is converted."""
    notes, bad = [], dict(bp=0, temp=0, pulse=0, spo2=0, tempF=0)
    sbp, dbp, pulse, temp, spo2 = (_num(r.get(k)) for k in ("bp_sys", "bp_dia", "pulse", "temp", "spo2"))
    if sbp is not None and not 40 <= sbp <= 300:
        notes.append(f"BP {sbp:g} is impossible -> treated as missing"); bad["bp"] = 1; sbp = dbp = None
    if dbp is not None and not 20 <= dbp <= 200: dbp = None
    if pulse is not None and not 20 <= pulse <= 250:
        notes.append(f"Pulse {pulse:g} impossible -> missing"); bad["pulse"] = 1; pulse = None
    if spo2 is not None and not 50 <= spo2 <= 100:
        notes.append(f"SpO2 {spo2:g} impossible -> missing"); bad["spo2"] = 1; spo2 = None
    if temp is not None and not 34 <= temp <= 43:
        if 93 <= temp <= 110:
            notes.append(f"Temp {temp:g} looks like Fahrenheit -> {(temp - 32) * 5 / 9:.1f} C"); temp = (temp - 32) * 5 / 9; bad["tempF"] = 1
        else:
            notes.append(f"Temp {temp:g} impossible -> missing"); bad["temp"] = 1; temp = None
    return dict(sbp=sbp, dbp=dbp, pulse=pulse, temp=temp, spo2=spo2, bad=bad, notes=notes)

def apply_rules(v, complaint):
    """Returns (level or None, list of fired rule names, red-flag symptom names). Most urgent wins."""
    fired, lv = [], []
    if v["spo2"] is not None and v["spo2"] < 90: fired.append(RULE_TABLE[0][0]); lv.append(1)
    if v["sbp"] is not None and v["sbp"] < 90: fired.append(RULE_TABLE[1][0]); lv.append(1)
    if v["pulse"] is not None and (v["pulse"] > 150 or v["pulse"] < 40): fired.append(RULE_TABLE[2][0]); lv.append(1)
    elif v["pulse"] is not None and v["pulse"] > 130: fired.append(RULE_TABLE[3][0]); lv.append(2)
    if v["temp"] is not None and v["temp"] > 40.0: fired.append(RULE_TABLE[4][0]); lv.append(2)
    flags = red_flags(complaint)
    if flags: fired.append(f"Red-flag symptom: {', '.join(flags)}"); lv.append(2)
    return (min(lv) if lv else None), fired, flags

# ---------- features ----------
COND_KEYS = ["diabetes", "hypertension", "heart", "asthma", "ckd"]
def _prep(df):
    recs = []
    for r in df.to_dict("records"):
        v = clean_vitals(r); lvl, fired, flags = apply_rules(v, r.get("complaint", ""))
        conds = str(r.get("known_conditions", "")).lower(); meds = str(r.get("medications", "")).lower()
        n_meds = 0 if meds in ("", "none", "nan") else len(re.split(r"[,;]", meds))
        recs.append(dict(v=v, rule_level=lvl, fired=fired, flags=flags, n_meds=n_meds,
                         age=_num(r.get("age")) or 40, male=1 if str(r.get("sex", "M")).upper().startswith("M") else 0,
                         conds=[int(k in conds) for k in COND_KEYS], text=str(r.get("complaint", ""))))
    return recs

def _numeric(recs):
    rows = []
    for p in recs:
        v = p["v"]; sbp, pulse = v["sbp"], v["pulse"]
        rows.append([p["age"], p["male"], p["age"] < 12, *(-1 if v[k] is None else v[k] for k in ("sbp", "dbp", "pulse", "temp", "spo2")),
                     *(v[k] is None for k in ("sbp", "pulse", "temp", "spo2")), *v["bad"].values(),
                     (pulse / sbp) if (pulse and sbp) else -1, p["n_meds"], *p["conds"], *(f in p["flags"] for f in FLAG_NAMES)])
    return np.array(rows, dtype=float)

class TriageSystem:
    def __init__(self): self.tfidf = None; self.level_m = None; self.dept_m = None; self.dept_classes = None

    def _X(self, recs, fit=False):
        text = [p["text"].lower() for p in recs]
        T = self.tfidf.fit_transform(text) if fit else self.tfidf.transform(text)
        return sparse.hstack([sparse.csr_matrix(_numeric(recs)), T]).tocsr()

    def fit(self, df):
        recs = _prep(df)
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=1500, sublinear_tf=True)
        X = self._X(recs, fit=True)
        kw = dict(n_estimators=250, learning_rate=0.08, num_leaves=31, subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=42)
        self.level_m = lgb.LGBMClassifier(objective="multiclass", **kw).fit(X, df["true_level"].astype(int) - 1)
        self.dept_classes = sorted(df["true_dept"].unique())
        self.dept_m = lgb.LGBMClassifier(objective="multiclass", **kw).fit(X, df["true_dept"].map(self.dept_classes.index))
        return self

    def predict_df(self, df, use_rules=True, cost_aware=True):
        recs = _prep(df); X = self._X(recs)
        P = self.level_m.predict_proba(X); D = self.dept_m.predict_proba(X)
        E = P @ C                                                # expected cost of each possible decision
        plain = P.argmax(1) + 1
        best = E.argmin(1) + 1 if cost_aware else plain
        exp_cost = E.min(1)
        abstain_model = (exp_cost > ABSTAIN_COST) if cost_aware else np.zeros(len(df), bool)
        out = []
        for i, p in enumerate(recs):
            lvl = None if abstain_model[i] else int(best[i])
            rl = p["rule_level"] if use_rules else None
            final = lvl if rl is None else (rl if lvl is None else min(lvl, rl))
            dept = self.dept_classes[int(D[i].argmax())]
            if final is not None and final <= 2 and D[i].max() < .5: dept = "Emergency"
            out.append(dict(final_level=final, abstained=final is None, provisional_level=int(best[i]), model_level=int(plain[i]),
                            rule_level=rl, rules_fired=p["fired"] if use_rules else [], red_flags=p["flags"], dept=dept,
                            dept_conf=float(D[i].max()), exp_cost=float(exp_cost[i]), probs=P[i].round(3).tolist(), notes=p["v"]["notes"]))
        return pd.DataFrame(out)

    def predict_one(self, rec):
        t0 = time.perf_counter(); r = self.predict_df(pd.DataFrame([rec])).iloc[0].to_dict()
        r["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1); return r

    def save(self, path): joblib.dump(self, path)
    @staticmethod
    def load(path): return joblib.load(path)
