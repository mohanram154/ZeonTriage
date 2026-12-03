"""Synthetic OPD intake generator (stand-in for the organisers' 30k HC-01 file).
Columns: patient_id, age, sex, bp_sys, bp_dia, pulse, temp, spo2, complaint,
known_conditions, medications, true_level, true_dept, is_emergency
"""
import numpy as np, pandas as pd

# name, level, dept, weight, vitals {sbp,dbp,pulse,temp,spo2: (mean, sd)}, age range, complaint phrases
N = dict(sbp=(122, 12), dbp=(78, 8), pulse=(80, 10), temp=(36.8, .3), spo2=(97.5, 1.2))
def V(**k): return {**N, **k}
CONDS = [
 ("heart_attack", 1, "Cardiology", .014, V(sbp=(110, 25), pulse=(100, 20), spo2=(94, 4)), (45, 85),
  ["chest pain spreading to left arm", "seene mein dard aur pasina", "nenju vali romba, viyarvai", "heart pain with sweating", "chest pain and cold sweat", "chest pain", "chest pain", "seene mein dard", "chest pain since morning", "nenju vali"]),
 ("resp_failure", 1, "Emergency", .009, V(pulse=(112, 14), spo2=(87, 5)), (30, 85),
  ["cannot breathe properly", "saans nahi aa rahi", "moochu thinaral romba", "breathless and lips blue", "breathless", "saans phool rahi", "breathless", "moochu thinaral"]),
 ("stroke", 1, "Neurology", .009, V(sbp=(175, 20), dbp=(100, 10)), (50, 88),
  ["face drooping and slurred speech", "muh tedha bolne mein dikkat", "pesa mudiyala kai kaal vaadhu", "sudden weakness one side of body", "sudden weakness", "feeling weak", "kamzori", "sorvu"]),
 ("major_bleed", 1, "Emergency", .007, V(sbp=(88, 14), dbp=(50, 8), pulse=(125, 10)), (18, 70),
  ["heavy bleeding after accident", "bahut khoon beh raha hai", "accident aagi ratham niraya", "vehicle accident bleeding from head"]),
 ("sepsis", 1, "Emergency", .007, V(sbp=(92, 12), dbp=(52, 6), pulse=(122, 10), temp=(39.8, .7)), (20, 85),
  ["high fever and confused not responding", "tez bukhar aur behoshi", "kaichal romba mayakkam", "fever with fits", "high fever", "high fever", "tez bukhar", "kaichal romba"]),
 ("severe_abd", 2, "Surgery", .04, V(pulse=(98, 10), temp=(37.6, .5)), (15, 75),
  ["severe stomach pain with vomiting", "pet mein bahut dard ulti", "vayiru vali thaanga mudiyala"]),
 ("asthma_attack", 2, "Medicine", .03, V(pulse=(105, 10), spo2=(92, 2)), (10, 70),
  ["wheezing and difficulty breathing", "dama ka attack saans phool rahi", "moochu izhukkudhu wheezing"]),
 ("fracture", 2, "Orthopaedics", .04, V(pulse=(92, 10)), (8, 80),
  ["leg injury cannot walk swelling", "haath toot gaya lagta hai", "kaal murichiruchu vali"]),
 ("child_high_fever", 2, "Paediatrics", .04, V(temp=(39.5, .5), pulse=(120, 12)), (1, 11),
  ["child high fever since 2 days", "bachche ko tez bukhar", "kuzhandhaikku kaichal"]),
 ("pregnancy_danger", 2, "Obstetrics", .02, V(sbp=(135, 12), pulse=(100, 10)), (20, 38),
  ["pregnant and bleeding with pain", "garbhavati hai khoon aa raha", "karpam ratham pokkudhu"]),

 # look-alikes: same words / vitals as emergencies but NOT emergencies (this is what makes triage hard)
 ("chest_wall_pain", 4, "Medicine", .035, V(), (20, 70),
  ["chest pain on movement after lifting", "seene mein dard khansi ke baad", "nenju vali irumum bodhu", "chest pain only when pressing", "chest pain", "chest pain", "seene mein dard", "chest pain since morning", "nenju vali"]),
 ("acid_reflux", 3, "Medicine", .025, V(pulse=(86, 8)), (20, 75),
  ["chest burning pain after food", "seene mein jalan khana khane ke baad", "chest vali sappittu piragu", "chest pain", "seene mein dard", "chest pain since morning"]),
 ("anxiety_breathless", 4, "Medicine", .02, V(pulse=(96, 12), spo2=(98, 1)), (15, 55),
  ["breathless and anxious", "saans phoolna tension mein", "moochu thinaral bayam", "breathless", "breathless", "saans phool rahi", "moochu thinaral"]),
 ("dizzy_weak", 3, "Medicine", .02, V(sbp=(104, 10), pulse=(94, 10)), (30, 85),
  ["feeling dizzy and weak", "chakkar aa raha kamzori", "mayakkam sorvu", "sudden weakness", "feeling weak", "kamzori", "sorvu"]),
 ("hypertension_high", 3, "Medicine", .02, V(sbp=(172, 14), dbp=(104, 8)), (40, 85),
  ["headache and high bp", "sir dard aur bp high", "thalai vali bp athigam"]),
 ("viral_high_fever", 3, "Medicine", .02, V(temp=(39.5, .5), pulse=(104, 10)), (10, 70),
  ["high fever with chills", "tez bukhar kaanpna", "kaichal nadukkam", "high fever", "high fever", "tez bukhar", "kaichal romba"]),
 ("fever_cough", 3, "Medicine", .15, V(temp=(38.4, .5), spo2=(96, 1.2)), (5, 80),
  ["fever and cough for 3 days", "bukhar aur khansi 3 din se", "kaichal irumal moonu naala"]),
 ("uti", 3, "Medicine", .05, V(temp=(37.8, .4)), (15, 80),
  ["burning urination and fever", "peshab mein jalan", "siruneer erichal"]),
 ("diabetes_high", 3, "Medicine", .05, V(), (35, 80),
  ["sugar high feeling weak", "sugar badh gaya kamzori", "sugar athigam sorvu"]),
 ("throat_ear", 3, "ENT", .05, V(temp=(37.6, .4)), (5, 70),
  ["severe throat pain cannot swallow", "gale mein bahut dard", "thondai vali"]),
 ("mild_fever", 4, "Medicine", .16, V(temp=(37.9, .3)), (5, 75),
  ["mild fever and body ache", "halka bukhar badan dard", "lesa kaichal udambu vali"]),
 ("headache", 4, "Medicine", .08, V(), (15, 70),
  ["headache since morning", "sir dard subah se", "thalai vali"]),
 ("gastro", 4, "Medicine", .08, V(pulse=(88, 8)), (5, 75),
  ["loose motions since yesterday", "dast ho rahe hain", "vayitru pokku"]),
 ("skin", 5, "Dermatology", .06, V(), (5, 75),
  ["itchy rash on arm", "skin mein khujli", "thol arippu"]),
 ("refill", 5, "Medicine", .07, V(), (35, 85),
  ["need bp medicine refill", "dawai khatam refill chahiye", "maathirai theernduduchu"]),
 ("minor_wound", 5, "Surgery", .04, V(), (8, 70),
  ["small cut on finger", "ungli kat gayi", "viral la sinna kaayam"]),
]
VAGUE = ["not feeling well", "pain", "weakness", "feeling tired", "body not ok", "udambu sari illa"]
OVER = ["very severe unbearable ", "bahut zyada ", "romba romba "]
CONDITIONS = ["diabetes", "hypertension", "heart disease", "asthma", "ckd"]
MEDS = ["metformin", "amlodipine", "atenolol", "salbutamol", "aspirin", "telmisartan", "insulin", "paracetamol"]

def _typo(s, rng):
    if len(s) < 6 or rng.random() > .15: return s
    i = int(rng.integers(1, len(s) - 1)); return s[:i] + s[i + 1:]

def generate(n=30000, seed=7):
    rng = np.random.default_rng(seed)
    w = np.array([c[3] for c in CONDS]); w = w / w.sum()
    rows = []
    for i, ci in enumerate(rng.choice(len(CONDS), size=n, p=w)):
        name, lvl, dept, _, vit, (a0, a1), phr = CONDS[ci]
        age = int(rng.integers(a0, a1 + 1)); sex = "F" if (name == "pregnancy_danger" or rng.random() < .5) else "M"
        v = {k: rng.normal(*vit[k]) for k in vit}
        atypical = lvl == 1 and rng.random() < .25                                # atypical emergency: near-normal vitals
        if atypical: v = {k: .35 * v[k] + .65 * N[k][0] + rng.normal(0, N[k][1] * .5) for k in v}
        complaint = phr[int(rng.integers(len(phr)))]
        if lvl == 1 and rng.random() < (.30 if atypical else .12): complaint = VAGUE[int(rng.integers(len(VAGUE)))]      # under-reporting
        if lvl >= 4 and rng.random() < .08: complaint = OVER[int(rng.integers(len(OVER)))] + complaint  # over-reporting
        if lvl > 1 and rng.random() < .07: complaint = VAGUE[int(rng.integers(len(VAGUE)))]   # vague complaints are common in mild cases too
        complaint = _typo(complaint, rng)
        sbp, dbp, pulse, temp, spo2 = round(v["sbp"]), round(v["dbp"]), round(v["pulse"]), round(v["temp"], 1), round(min(v["spo2"], 100))
        if rng.random() < .015: sbp = dbp = 0                                   # mis-entered BP
        if rng.random() < .03: temp = round(temp * 9 / 5 + 32, 1)               # entered in F (e.g. 96-103)
        for k in ("bp", "pulse", "temp", "spo2"):                               # missing vitals
            if rng.random() < .05:
                if k == "bp": sbp = dbp = np.nan
                elif k == "pulse": pulse = np.nan
                elif k == "temp": temp = np.nan
                else: spo2 = np.nan
        conds = [c for c in CONDITIONS if rng.random() < (.25 if age > 50 else .05)]
        meds = [m for m in MEDS if rng.random() < (.2 if conds else .04)]
        true_level = lvl
        if lvl > 1 and rng.random() < .03: true_level = int(np.clip(lvl + rng.choice([-1, 1]), 2, 5))  # label noise
        rows.append(dict(patient_id=f"P{i:05d}", age=age, sex=sex, bp_sys=sbp, bp_dia=dbp, pulse=pulse, temp=temp, spo2=spo2,
                         complaint=complaint, known_conditions=", ".join(conds) or "none", medications=", ".join(meds) or "none",
                         true_level=true_level, true_dept=dept, is_emergency=int(lvl == 1)))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import os; os.makedirs("data", exist_ok=True)
    df = generate(); df.to_csv("data/intake_synthetic.csv", index=False)
    print(df.shape, "emergency share:", round(df.is_emergency.mean(), 3)); print(df.head())
