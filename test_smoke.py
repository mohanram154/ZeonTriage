"""Quick checks:  python test_smoke.py"""
from triage import clean_vitals, apply_rules, C, TriageSystem
import train

v = clean_vitals(dict(bp_sys=0, bp_dia=0, pulse=118, temp=96, spo2=89))
assert v["sbp"] is None and abs(v["temp"] - 35.6) < .1, v                      # BP 0 -> missing, temp 96 -> 35.6 C
lvl, fired, flags = apply_rules(v, "seene mein dard"); assert lvl == 1 and "chest pain" in flags
assert apply_rules(clean_vitals(dict(bp_sys=120, bp_dia=80, pulse=80, temp=37, spo2=98)), "itchy rash")[0] is None
assert C[0, 1] / C[3, 2] == 20                                                  # under-triage of Level 1 = 20x over-triage of Level 4
s = train.run()
r = s.predict_one(dict(age=62, sex="M", bp_sys=0, bp_dia=0, pulse=118, temp=98.4, spo2=89, complaint="seene mein dard, pasina", known_conditions="none", medications="none"))
assert r["final_level"] == 1 and r["latency_ms"] < 1000
print("All smoke tests passed.")
