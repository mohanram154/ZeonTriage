"""Zeon Triage - nurse screen.  Run:  streamlit run app.py"""
import json, os, datetime as dt, pandas as pd, streamlit as st
import train
from triage import RULE_TABLE, ABSTAIN_COST

st.set_page_config(page_title="Zeon Triage", page_icon="🩺", layout="wide")

@st.cache_resource(show_spinner="First run: generating data and training the model (about a minute)...")
def get_system(): return train.run()
system = get_system()

COL = {1: "#B03028", 2: "#D9622B", 3: "#C47800", 4: "#2E7D6B", 5: "#247A3C"}
NAME = {1: "EMERGENCY", 2: "EMERGENT", 3: "URGENT", 4: "LESS URGENT", 5: "NON-URGENT"}
PRESETS = {
 "Chest pain, BP mis-entered (deck example)": dict(age=62, sex="M", bp_sys=0, bp_dia=0, pulse=118, temp=98.4, spo2=89, complaint="seene mein dard, pasina", conds=[], meds=""),
 "Mild fever and body ache": dict(age=28, sex="F", bp_sys=118, bp_dia=76, pulse=84, temp=37.9, spo2=98, complaint="halka bukhar badan dard", conds=[], meds=""),
 "Vague complaint, normal vitals (atypical)": dict(age=66, sex="M", bp_sys=124, bp_dia=80, pulse=88, temp=36.8, spo2=96, complaint="feeling tired", conds=["hypertension"], meds="amlodipine"),
 "Child with high fever": dict(age=5, sex="M", bp_sys=100, bp_dia=60, pulse=124, temp=39.6, spo2=97, complaint="bachche ko tez bukhar", conds=[], meds=""),
}
CONDS = ["diabetes", "hypertension", "heart disease", "asthma", "ckd"]
def load_preset():
    for k, v in PRESETS[st.session_state.preset].items(): st.session_state["f_" + k] = v
if "f_age" not in st.session_state: st.session_state.preset = list(PRESETS)[0]; load_preset()
st.session_state.setdefault("queue", [])

st.title("🩺 Zeon Triage  |  OPD nurse screen")
st.caption("Decision support only. The nurse or doctor makes the final call.")
with st.sidebar:
    st.subheader("Hard-coded escalation rules")
    st.caption("These override the model, before any prediction is trusted.")
    st.dataframe(pd.DataFrame(RULE_TABLE, columns=["Rule", "Forces Level"]), hide_index=True, width="stretch")
    st.caption(f"If the model is unsure (expected cost > {ABSTAIN_COST:g}), the screen says 'cannot assess, send to nurse now'.")

tab1, tab2, tab3 = st.tabs(["Assess patient", "Priority queue", "Model report"])
with tab1:
    st.selectbox("Quick example", list(PRESETS), key="preset", on_change=load_preset)
    left, right = st.columns([1, 1.15])
    with left, st.form("intake"):
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 0, 120, key="f_age"); sex = c2.selectbox("Sex", ["M", "F"], key="f_sex")
        bp_sys = c1.number_input("BP systolic", 0, 400, key="f_bp_sys"); bp_dia = c2.number_input("BP diastolic", 0, 300, key="f_bp_dia")
        pulse = c1.number_input("Pulse /min", 0, 300, key="f_pulse"); spo2 = c2.number_input("SpO2 %", 0, 150, key="f_spo2")
        temp = st.number_input("Temperature (C or F, auto-detected)", 0.0, 150.0, step=0.1, key="f_temp")
        complaint = st.text_input("Chief complaint (any language / transliterated)", key="f_complaint")
        conds = st.multiselect("Known conditions", CONDS, key="f_conds"); meds = st.text_input("Medicines (comma separated)", key="f_meds")
        go = st.form_submit_button("Assess", type="primary", width="stretch")
    with right:
        if go:
            rec = dict(age=age, sex=sex, bp_sys=bp_sys, bp_dia=bp_dia, pulse=pulse, temp=temp, spo2=spo2, complaint=complaint,
                       known_conditions=", ".join(conds) or "none", medications=meds or "none")
            r = system.predict_one(rec); lv = r["final_level"]
            if r["abstained"]:
                st.markdown(f"<div style='background:#C47800;padding:18px;border-radius:12px;font-size:30px;font-weight:700;color:white'>CANNOT ASSESS - SEND TO NURSE NOW</div>", unsafe_allow_html=True)
                st.write(f"Model's provisional guess: Level {r['provisional_level']} (not trusted: expected cost {r['exp_cost']:.1f} > {ABSTAIN_COST:g}).")
            else:
                st.markdown(f"<div style='background:{COL[int(lv)]};padding:18px;border-radius:12px;font-size:34px;font-weight:700;color:white'>LEVEL {int(lv)} - {NAME[int(lv)]}</div>", unsafe_allow_html=True)
            st.markdown(f"**Department:** {r['dept']}"); st.markdown("**Red flags:** " + (", ".join(r["red_flags"]) or "none detected"))
            if r["rules_fired"]: st.error("Rule fired (overrides model): " + "; ".join(r["rules_fired"]))
            for n in r["notes"]: st.warning(n)
            st.caption(f"Response time {r['latency_ms']} ms  |  expected cost of decision {r['exp_cost']:.2f}")
            st.bar_chart(pd.DataFrame({"model probability": r["probs"]}, index=[f"L{i}" for i in range(1, 6)]))
            st.session_state.queue.append(dict(time=dt.datetime.now().strftime("%H:%M:%S"), age=age, sex=sex, complaint=complaint,
                priority=0 if r["abstained"] else int(lv), level="Send to nurse" if r["abstained"] else f"Level {int(lv)}", department=r["dept"]))
        else: st.info("Fill the intake form (or pick an example) and press Assess.")
with tab2:
    q = st.session_state.queue
    if q:
        st.dataframe(pd.DataFrame(q).sort_values(["priority", "time"]).drop(columns="priority"), hide_index=True, width="stretch")
        if st.button("Clear queue"): st.session_state.queue = []; st.rerun()
    else: st.info("Assessed patients appear here, most urgent first.")
with tab3:
    if os.path.exists(train.METRICS):
        m = json.load(open(train.METRICS)); st.caption(f"Held-out test: {m['n_test']} patients from {m['data']}. Median response time {m['median_latency_ms']:.0f} ms.")
        df = pd.DataFrame(m["results"]).set_index("system")
        st.metric("Emergency recall (full system)", f"{df.iloc[-1]['emergency_recall']:.1%}", f"missed {int(df.iloc[-1]['emergencies_missed'])} of {int(df.iloc[-1]['n_emergencies'])}")
        st.dataframe(df, width="stretch")
        st.caption("Cost per patient uses the asymmetric matrix: under-triaging a true Level-1 costs 20x per level; over-triage costs 1x per level; abstaining costs 2.")
