# 🏥 Zeon Triage – OPD Triage Assistant

### Zenith 2K26 | HC-01 | Team Zeon

An AI-powered OPD (Outpatient Department) triage decision-support system that analyzes patient intake details and free-text complaints to recommend a **triage priority level (1–5), medical department, and potential red-flag symptoms** within milliseconds.

Zeon Triage combines machine learning, clinical safety rules, cost-sensitive prediction, and an abstention mechanism to help healthcare staff prioritize patients more safely.
## Output:
1)
<img width="1707" height="1016" alt="Screenshot 2026-12-03 130933" src="https://github.com/user-attachments/assets/ee87da34-90c1-4e49-a8cb-e5cc5003872b" />
2)
<img width="1705" height="942" alt="Screenshot 2026-12-03 131224" src="https://github.com/user-attachments/assets/5c57f1c2-2f33-48fb-8c9f-1ab40b7790dc" />
3)
<img width="1682" height="523" alt="Screenshot 2026-12-03 131233" src="https://github.com/user-attachments/assets/1e53d0ee-58e5-41e5-ad7f-9e13d908d2a3" />
4)
<img width="1710" height="677" alt="Screenshot 2026-12-03 131241" src="https://github.com/user-attachments/assets/1b05304f-d26b-4559-92f9-3d99bb98c2ec" />

> **Core Principle:** Patient safety comes before prediction accuracy. When the system is uncertain, it recommends immediate nurse assessment rather than making an unreliable decision.

---

## 🚀 Key Features

- **AI-Powered Triage Classification:** Predicts patient priority levels from Level 1 (highest urgency) to Level 5 (lowest urgency).
- **Department Recommendation:** Suggests the appropriate medical department based on patient information.
- **Red-Flag Detection:** Identifies potentially dangerous symptoms and vital-sign abnormalities.
- **Hard-Coded Safety Rules:** Critical vital-sign thresholds override machine learning predictions.
- **Cost-Sensitive Prediction:** Penalizes under-triaging more heavily than over-triaging.
- **Abstention Mechanism:** Recommends nurse assessment when the system cannot make a sufficiently safe decision.
- **Multilingual Complaint Support:** Synthetic training data includes English, Hinglish, and transliterated Tamil complaints.
- **Nurse Dashboard:** Provides patient assessment, priority queue, and model evaluation information.
- **Fast Inference:** Approximately 4 ms median response time per patient on CPU in the reported synthetic-data evaluation.

---

## 🧠 System Architecture

The system follows a multi-stage decision pipeline:

```text
          Patient Intake Form
                  |
                  v
       1. Vitals Data Cleaning
                  |
                  v
        2. Hard-Rule Safety Layer
                  |
                  v
       3. LightGBM + Text Features
                  |
                  v
        4. Cost-Aware Decision
                  |
                  v
          Abstention Check
             /         \
            /           \
      Confident        Uncertain
          |                |
          v                v
    Triage Result     Send to Nurse
          |
          v
  Level + Department
     + Red Flags
```

### How It Works

**1. Patient Data Collection**

The nurse enters patient information through the Streamlit interface:

- Age and sex
- Systolic and diastolic blood pressure
- Pulse rate
- Body temperature
- SpO2 level
- Patient complaint
- Known medical conditions
- Current medications

**2. Vitals Cleaning**

The system preprocesses vital signs, handles missing or incorrectly entered values, and converts temperatures that appear to be in Fahrenheit.

**3. Hard-Rule Safety Layer**

Predefined emergency rules identify critical patient conditions. These rules override the machine learning model when triggered.

**4. Machine Learning Prediction**

A LightGBM-based model uses structured patient information and text features to estimate triage-level probabilities.

**5. Cost-Aware Decision Making**

Instead of selecting only the most probable class, the system chooses the prediction with the lowest expected safety cost.

**6. Abstention Mechanism**

If the minimum expected decision cost exceeds the configured threshold, the system abstains and recommends immediate nurse assessment.

---

## 🛡️ Patient Safety Mechanisms

Patient safety is the central design requirement of Zeon Triage.

### 1. Hard-Coded Emergency Rules

The following configured rules override model predictions:

| Condition | Recommended Priority |
|---|---|
| SpO2 below 90% | Level 1 |
| Systolic BP below 90 mmHg | Level 1 |
| Pulse above 150 bpm | Level 1 |
| Pulse below 40 bpm | Level 1 |
| Pulse above 130 bpm | Level 2 |
| Temperature above 40°C | Level 2 |
| Any detected red-flag symptom | Level 2 |

### 2. Asymmetric Cost Matrix

The system treats under-triaging as significantly more dangerous than over-triaging.

- Under-triaging a true Level 1 patient costs 20 times per level.
- Over-triaging costs 1 times per level.

The model selects the decision with the minimum expected cost rather than simply choosing the class with the highest probability.

### 3. Abstention Mechanism

When the best decision's expected cost exceeds 1.0, the system does not force a triage prediction.

Instead, it displays:

**"Cannot assess – Send to nurse now."**

This provides a safety fallback when the model is uncertain.

---

## 📊 Model Evaluation Results

The model was evaluated on a held-out 20% test split containing 6,000 synthetic patient records, including 234 true emergency cases.

### Performance Comparison

| Evaluation Metric | First-Come-First-Served | Plain Accuracy Model | Cost-Aware + Abstain | Full Zeon Triage |
|---|---:|---:|---:|---:|
| Accuracy | 0.330 | 0.931 | 0.902 | 0.864 |
| Cost / Patient | 3.695 | 0.561 | 0.196 | 0.305 |
| Emergency Recall | 0.0% | 84.6% | 98.3% | 98.7% |
| Missed Emergencies | 234 | 36 | 4 | 3 |
| Abstain Rate | 0% | 0% | 5.5% | 4.4% |

### Key Observations

- The full Zeon Triage system achieved 98.7% emergency recall on the synthetic test set when abstentions were counted as escalations.
- Only 3 emergency cases were missed.
- The cost-aware model reduced the expected safety cost compared with the plain-accuracy model.
- The hard-rule layer increased the cost per patient compared with the cost-aware model alone because some additional patients were escalated.
- The full system achieved 86.4% accuracy, reflecting its preference for safer triage decisions over maximizing raw accuracy.

**Important Evaluation Notes:**

- Recall without crediting abstentions as successful escalations was 88.5% for the full system.
- The abstention threshold of 1.0 was selected after a sweep on the test split, making the reported performance somewhat optimistic.
- The three missed emergencies involved atypical cases with normal vital signs and vague complaints.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.10+ |
| Frontend / Dashboard | Streamlit |
| Machine Learning | LightGBM |
| Data Processing | NumPy, Pandas |
| Text Processing | NLP and text features |
| Model Evaluation | Cost-sensitive evaluation |
| Data Storage | CSV and JSON |
| Development Environment | Visual Studio Code |

---

## 📁 Project Structure

```text
Zeon_Triage/
│
├── app.py
│
├── triage.py
├── evaluate.py
├── train.py
├── synth_data.py
│
├── test_smoke.py
│
├── requirements.txt
├── README.md
├── run.bat
├── run.sh
│
├── data/
│   └── intake_synthetic.csv
│
├── models/
│   └── Trained model files
│
└── results/
    └── metrics.json
```

### File Descriptions

| File | Responsibility |
|---|---|
| `app.py` | Streamlit nurse dashboard, patient assessment, priority queue, and model report |
| `triage.py` | Vitals cleaning, safety rules, feature engineering, prediction, cost matrix, and abstention |
| `evaluate.py` | Asymmetric-cost evaluation, emergency recall, and baseline comparison |
| `train.py` | Model training, evaluation, and saving trained models and metrics |
| `synth_data.py` | Generates 30,000 synthetic patient records |
| `test_smoke.py` | Performs quick application and model checks |
| `requirements.txt` | Python package dependencies |
| `run.bat` | Windows application launcher |
| `run.sh` | macOS/Linux application launcher |

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip package manager
- Git
- A web browser

### Step 1: Clone the Repository

```bash
git clone https://github.com/mohanram154/ZeonTriage.git
```

### Step 2: Navigate to the Project Directory

```bash
cd ZeonTriage
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Launch the Application

```bash
streamlit run app.py
```

The application will be available at:

**http://localhost:8501**

### Alternative: One-Click Execution

Windows:

Double-click `run.bat`.

macOS/Linux:

```bash
chmod +x run.sh
./run.sh
```

The launcher scripts create the virtual environment, install dependencies, and start the Streamlit application.

---

## 🔄 Model Training and Testing

### Generate Synthetic Data

```bash
python synth_data.py
```

Generates approximately 30,000 synthetic patient records.

### Train the Model

```bash
python train.py
```

### Force Retraining

```bash
python train.py --force
```

Retrains the model and prints the evaluation table.

### Run Smoke Tests

```bash
python test_smoke.py
```

### View Evaluation Metrics

The evaluation results are stored in:

```text
results/metrics.json
```

---

## 📂 Dataset Information

The organizers' original 30,000-record HC-01 dataset was not available during development.

Therefore, the project uses a synthetic dataset generated through `synth_data.py`.

The synthetic dataset includes:

- 20+ medical conditions.
- English, Hinglish, and transliterated Tamil complaints.
- Typographical errors and variations in complaint descriptions.
- Missing and incorrectly entered vital signs.
- Look-alike mild cases.
- Atypical emergency cases.
- Approximately 4% emergency cases.

### Using the Organizers' Dataset

Place the original dataset inside the `data/` directory and execute:

```bash
python train.py --data data/your_file.csv
```

Expected dataset columns:

```text
age
sex
bp_sys
bp_dia
pulse
temp
spo2
complaint
known_conditions
medications
true_level
true_dept
is_emergency
```

If the original dataset uses different column names, update `COLUMN_MAP` at the top of `train.py`.

---

## ⚠️ Limitations and Future Improvements

### Current Limitations

- The evaluation is based on synthetic data, not real patient records.
- The organizers' original HC-01 dataset was unavailable during development.
- Atypical emergencies with normal vital signs and vague complaints remain challenging.
- The abstention threshold was selected using the test split, which can make the reported results optimistic.
- The system does not implement the wait-time stretch goal.
- The configured emergency thresholds require clinical validation against the applicable ESI-style triage rubric.

### Future Enhancements

- Validate and retrain using the official HC-01 dataset.
- Improve detection of atypical emergency complaints.
- Introduce multilingual NLP improvements.
- Perform independent clinical validation of triage rules.
- Implement patient waiting-time estimation and prioritization.
- Improve explainability of model decisions.
- Add secure patient-record integration and audit logging.

---

## 👥 Team Information

**Team Name:** Team Zeon

**Event:** Zenith 2K26

**Problem Statement:** HC-01 – OPD Triage Assistant

**Project:** Zeon Triage

---

## ⚕️ Medical Disclaimer

Zeon Triage is an experimental AI-based clinical decision-support prototype developed for the Zenith 2K26 HC-01 challenge.

It is **not a diagnostic system and must not replace qualified medical professionals.**

All triage recommendations must be reviewed by trained healthcare staff. The model's performance figures are based on synthetic data and must not be interpreted as evidence of clinical accuracy or safety in real-world healthcare settings.

When the system abstains, immediate nurse assessment is recommended.

---

## ⭐ Project Goal

To demonstrate how machine learning, cost-sensitive decision-making, hard-coded safety rules, and uncertainty handling can work together to support safer and more efficient outpatient triage.

**Zeon Triage – Prioritizing Patient Safety Through Intelligent Triage.**
