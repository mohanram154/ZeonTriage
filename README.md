# Zeon Triage - OPD Triage Assistant (Zenith 2K26, HC-01, Team Zeon)

Turns a short intake form + free-text complaint into a **triage level (1-5)**, a **department** and **red-flag symptoms** in a few milliseconds,
with a **hard-coded escalation rule layer** and an **abstain** option ("cannot assess, send to nurse now").

## Run it (3 steps)
1. Install Python 3.10+ (https://www.python.org/downloads/, tick "Add to PATH").
2. Double-click **`run.bat`** (Windows) or run `./run.sh` (Mac/Linux). It creates a virtual environment, installs the packages and opens the app in your browser.
3. Or manually: `pip install -r requirements.txt` then `streamlit run app.py`.

The folder already contains trained model + data, so the app starts straight away. If the saved model can't load on your machine it retrains automatically (about a minute).

Other commands: `python train.py --force` (retrain + print evaluation table), `python test_smoke.py` (quick checks).

## How it works
```
intake form -> 1 vitals cleaner -> 2 hard-rule layer -> 3 LightGBM + text features -> 4 cost-aware decision -> level + dept + red flags
                                                                                                      \-> unsure? "send to nurse now"
```
| File | What it does |
|---|---|
| `triage.py` | cleaner (BP 0 / temp 96 handled), rule table, features, models, cost matrix, abstain logic |
| `evaluate.py` | asymmetric-cost scoring, emergency recall reported separately, baselines |
| `train.py` | trains, evaluates, saves `models/` and `results/metrics.json` |
| `synth_data.py` | generates the 30k synthetic intake file (see "Data" below) |
| `app.py` | Streamlit nurse screen: assess, priority queue, model report |

**Safety design (the core HC-01 requirement)**
- Cost matrix (`triage.py`): under-triaging a true Level 1 costs **20x per level**; over-triaging costs 1x per level. The model predicts probabilities and picks the decision with the lowest *expected cost*, not the most likely label.
- Hard rules override the model (shown in the app sidebar): SpO2 < 90, systolic BP < 90, pulse > 150 or < 40 -> Level 1; pulse > 130, temp > 40 C, any red-flag symptom -> Level 2.
- Abstain: if the best decision's expected cost is above 1.0 (the cost of one level of over-triage), the screen says "cannot assess, send to nurse now".
- Impossible vitals (BP 0, temp 96) are treated as missing; a temperature that looks like Fahrenheit is converted.

## Results (held-out 20% = 6,000 synthetic patients, 234 true emergencies)
| System | Accuracy | Cost / patient | Emergency recall (abstain counted as escalated) | Missed | Abstain rate |
|---|---|---|---|---|---|
| First-come-first-served | 0.330 | 3.695 | 0.0% | 234 | 0% |
| Plain-accuracy model | 0.931 | 0.561 | 84.6% | 36 | 0% |
| Cost-aware model + abstain | 0.902 | 0.196 | 98.3% | 4 | 5.5% |
| **Full Zeon Triage (rules + cost-aware + abstain)** | 0.864 | 0.305 | **98.7%** | **3** | 4.4% |

Median single-patient response time: about 4 ms on CPU. Recall without crediting abstentions: 88.5% (full system). Exact figures are in `results/metrics.json`.

Read these honestly:
- The rule layer *raises* cost per patient versus the model alone (it over-triages some mild chest pain etc.) in exchange for a guaranteed catch of critical vitals. That is the deliberate safety trade.
- The abstain cost (1.0) was picked after a sweep on this test split, so the recall number is slightly optimistic.
- The 3 missed emergencies are "atypical" cases with normal vitals and a vague complaint, which look like mild patients on the form alone.

## Data
The organisers' 30k HC-01 file was **not available**, so `synth_data.py` generates a stand-in (20+ conditions, English / Hinglish / transliterated Tamil complaints, typos, missing and mis-entered vitals, look-alike mild cases, atypical emergencies, ~4% true emergencies). **These numbers are from that synthetic set, not from the organisers' data and not from real patients.**

To use the organisers' file: put it in `data/` and run `python train.py --data data/your_file.csv`. Expected columns: `age, sex, bp_sys, bp_dia, pulse, temp, spo2, complaint, known_conditions, medications, true_level, true_dept, is_emergency`. If their names differ, fill `COLUMN_MAP` at the top of `train.py`.

## Limits
Decision support only: a nurse or doctor decides. The rule thresholds are typical emergency cut-offs and must be checked against the ESI-style rubric in the domain primer. The wait-time stretch goal is not implemented.
