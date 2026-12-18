# Arundhati Hospital & Medical College — Offline OPD Triage Assistant

A 100% offline, CPU-only, clinician-assisting Outpatient Department (OPD) triage system designed for high-volume walk-in workflows at **Arundhati Hospital & Medical College, Dundigal, Hyderabad, Telangana**. 

- **Zero-Vital & Multi-Layer Safety Net:** Combines a **Layer 0 visual/crash bypass** (immediate Level 1 routing for unresponsive, apnoeic, choking, seizing, or heavily bleeding arrivals without waiting for BP/sugar/SpO2) with age-adjusted vital rules, **NEWS2**, **qSOFA**, and **Shock Index**.
- **Multilingual Stacked ML Engine:** Normalizes **English, Hinglish/Hindi, Telugu, and Tamil** complaints with negation handling and runs a locally trained **Stacked Clinical Ensemble** (`LogisticRegression` + calibrated `LinearSVC` + `HistGradientBoostingClassifier`).

OUTPUT:
## 1 ) DashBoard Page
<img width="1792" height="1015" alt="image" src="https://github.com/user-attachments/assets/0e26d3da-04af-47bf-a026-a220d86d601a" />

## 2 ) Severity prediction(Level 1 and Level 2)
<img width="1807" height="1026" alt="image" src="https://github.com/user-attachments/assets/36a48983-810c-4d02-8317-0f57748ee520" />

## 2 ) Severity prediction(Level 1 and Level 2)
<img width="1797" height="1030" alt="image" src="https://github.com/user-attachments/assets/7cc5b09f-a17d-4092-afa5-6c22d0a7d975" />

## 3 ) Token Generation
<img width="1005" height="811" alt="image" src="https://github.com/user-attachments/assets/ff3dc6ca-c733-4077-81de-61382ae87c1d" />

---

# Arundhati Hospital & Medical College — Offline OPD Triage Assistant

**100% Offline • CPU-Only • Human-in-the-Loop • EN / Hinglish / Telugu / Tamil • Python & Streamlit**

An offline clinician-assisting Outpatient Department (OPD) triage decision-support system modeled for **Arundhati Hospital & Medical College, Dundigal, Hyderabad, Telangana**. Built to replace unsafe First-Come, First-Served (FCFS) queues, it converts messy, multilingual front-desk intakes into prioritized acuity levels (**`1`–`5`** or **`ABSTAIN`**), validated OPD department routing, micro-F1-tuned red-flag alerts, and printable HTML/PDF priority token slips in milliseconds—with zero external API calls or internet dependency.

> **Clinical Disclaimer:** Human-in-the-Loop decision-support prototype trained on hackathon/synthetic intake data. It assists desk nurses with prioritization and does not replace licensed medical judgment or autonomous diagnosis.

---

## 1. Problem Solved & Core Capabilities

High-volume government and teaching hospital OPDs face three triage bottlenecks: critical cases (silent hypoxia, early shock, cardiac chest pain, sepsis, obstetric hypertension) waiting in FCFS lines behind routine refills; noisy multilingual notes with unit typos (`°F` typed in `°C` fields) and swapped BP values; and **zero-vital crash arrivals** (unconscious, apnoeic, choking, seizing, massive bleeding) where staff cannot delay resuscitation to measure BP, sugar, or SpO2.

This system addresses all three through a four-stage offline pipeline:
- **Vital Sanitization & Clinical Acuity (`vitals.py`):** Auto-converts `86–113°F → °C`, swaps inverted BP (`DBP > SBP`), filters `0`/out-of-bounds typos to `NaN`, and computes **MAP**, **Pulse Pressure**, **Shock Index**, **Modified Shock Index**, partial **NEWS2**, and **qSOFA**.
- **3-Layer Deterministic Safety Net (`escalation.py`):** Enforces a **Layer 0 Zero-Vital Crash Bypass** (1-click visual crash checkboxes + negation-safe life-threat patterns → immediate **Level 1**), **Layer 1** age-adjusted paediatric/adult/pregnancy vital & GRBS overrides, and **Layer 2** Shock Index / NEWS2 / qSOFA / anticoagulated trauma alerts. Never downgrades an active emergency.
- **Multilingual Stacked ML Ensemble (`features.py`, `model_heads.py`):** Normalizes English, Hinglish/Hindi, Telugu, and Tamil shorthand with prefix/suffix negation tagging (`"no chest pain"` / `"nenju vali illai"` → `neg_sym_chest_pain`), then blends `LogisticRegression`, calibrated `LinearSVC`, and `HistGradientBoostingClassifier` using out-of-fold log-loss weights.
- **Safety-First Cost Optimization & Offline Dashboard (`cost_optimizer.py`, `app.py`, `queue_sim.py`):** Optimizes directly against the official **20× missed-emergency cost table** (`hackathon_strict`), includes a **Real-World Calibrated** toggle for live hospital demos, prints HTML-escaped OPD token slips, and simulates FCFS vs. Priority wait-time savings.

---

## 2. Architecture & Repository Structure

Core clinical logic, ML training/inference, and submission validation are fully decoupled from the Streamlit UI so they run and test independently.

```mermaid
flowchart LR
    DATA[("data/\n(Git-ignored)")] --> TRAIN["train.py\n(vitals → features → stacked ensemble)"]
    TRAIN --> MOD[("models/triage_bundle.joblib\n(Git-ignored)")]
    MOD --> PRED["predict.py\n(escalation + cost optimizer)"] --> SUB["submission/\nH1_predictions.csv"]
    SUB --> QSIM["queue_sim.py\n(FCFS vs. Priority)"]
    UI["app.py\n(Offline Nurse Dashboard)"] --> VIT["vitals.py + escalation.py"] --> MOD --> COST["cost_optimizer.py"] --> SLIP["Printable HTML/PDF\nOPD Token Slip"]
```

### Submission-Compliant Layout (`teamID_H1.zip`)
Top-level contains strictly `.gitignore`, `README.md`, `submission/`, and `FULL_CODE/`. Large/pack folders (`data/`, `models/`, `.env`, `.venv/`, `node_modules/`) are excluded in `.gitignore`, while `submission/H1_predictions.csv` is explicitly tracked.

```text
teamID_H1/
├── .gitignore                         # Excludes data/, models/, .env, .venv/, node_modules/
├── README.md                          # Setup, architecture, scoring, tests & declarations
├── submission/
│   └── H1_predictions.csv             # Official validated 5-column test predictions
└── FULL_CODE/
    ├── config.py                      # Central paths, VITAL_BOUNDS, CRITICAL_VITALS, COSTS
    ├── vitals.py                      # Vital cleaning, °F→°C, BP swap, MAP, NEWS2, qSOFA, Shock Index
    ├── escalation.py                  # Layer 0 zero-vital bypass + Layer 1–2 safety overrides
    ├── cost_optimizer.py              # Dual-mode 6×6 Bayes cost engine + official evaluate metrics
    ├── features.py                    # Multilingual EN/Hinglish/Telugu/Tamil + negation TF-IDF fusion
    ├── model_heads.py                 # StackedClinicalEnsemble (LR + Calibrated LinearSVC + HistGB)
    ├── train.py                       # 4-head training, CV benchmark & red_flag_micro_F1 tuning
    ├── predict.py                     # Validated batch CLI generating submission/H1_predictions.csv
    ├── queue_sim.py                   # Discrete-event FCFS vs. Priority emergency wait simulator
    ├── generate_demo_data.py          # Optional synthetic multilingual CSV generator for quick tests
    ├── app.py                         # Offline White & Violet Streamlit dashboard + token printer
    ├── requirements.txt               # Python dependencies (Python 3.10+)
    ├── run_app.bat                    # Windows quick-launch script (telemetry disabled)
    ├── assets/                        # Optional aims_logo.png & hospital_bg.gif/.png/.jpg
    └── tests/
        └── test_safety.py             # 13 automated safety, scoring, format & smoke tests
```

---

## 3. Setup, Data Location & How to Run

### Step 1 — Environment & Dependencies (Python 3.10+, CPU-Only)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r FULL_CODE/requirements.txt
```
*(For air-gapped installation: download wheels online once with `pip download -r FULL_CODE/requirements.txt -d wheelhouse`, then run `pip install --no-index --find-links=wheelhouse -r FULL_CODE/requirements.txt` offline.)*

### Step 2 — Where to Place Data & How to Generate Models
Because `data/` and `models/` are excluded from git, place the competition CSVs in a `data/` folder at the project root before training:
- `data/intake_train.csv`, `data/train_labels.csv`, `data/intake_test.csv`
- `data/departments.csv` (13 official department names), `data/red_flag_codes.csv`, `data/arrival_log.csv`
- *(Optional without pack data: run `python FULL_CODE/generate_demo_data.py` to populate synthetic multilingual CSVs.)*
- *(Optional UI branding: place `aims_logo.png` and `hospital_bg.gif`/`.png`/`.jpg` inside `FULL_CODE/assets/`; an inline SVG fallback renders automatically if omitted.)*

**Model Generation:** Models are trained locally from `data/` (no external weights are downloaded). Running `python FULL_CODE/train.py` builds and saves `models/triage_bundle.joblib`.

### Step 3 — Configuration & Optional Environment Variables
No API keys or `.env` secrets are required; all thresholds and paths live in `FULL_CODE/config.py`.
- `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1`: Optional on low-core CPUs to avoid BLAS contention during CV.
- `--cv-folds` (`train.py`, default `3`): Sets Baseline vs. Stacked CV folds (`0` skips CV report).
- `--mode` (`predict.py`, default `hackathon_strict`): Switches between official `evaluate.py` cost matrix (`hackathon_strict`) and graded hospital OPD mode (`real_world`).

### Step 4 — Train, Generate Submission, Simulate & Launch Demo
```powershell
# 1. Train 4-head stacked ensemble -> models/triage_bundle.joblib
python FULL_CODE/train.py

# 2. Generate strictly validated predictions -> submission/H1_predictions.csv
python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv --mode hackathon_strict

# 3. Simulate FCFS vs. Triage-Priority emergency wait-time savings
python FULL_CODE/queue_sim.py --arrivals data/arrival_log.csv --preds submission/H1_predictions.csv

# 4. Launch offline dashboard at http://localhost:8501 (or double-click FULL_CODE/run_app.bat)
python -m streamlit run FULL_CODE/app.py --browser.gatherUsageStats false
```

---

## 4. Submission Output & Official Scoring Alignment

`FULL_CODE/predict.py` validates every output row before writing `submission/H1_predictions.csv`:

| Column | Allowed Values | Empty Allowed? |
|---|---|---|
| `visit_id` | Every unique `visit_id` from `data/intake_test.csv` (1-to-1 match, zero missing rows) | No |
| `triage_level` | `1`, `2`, `3`, `4`, `5`, or `ABSTAIN` (`1` = most urgent) | No |
| `department` | Exact match to one of the 13 names in `data/departments.csv` (case-insensitive) | Only when `triage_level` is `ABSTAIN` |
| `red_flags` | `;`-separated codes validated against `data/red_flag_codes.csv` | Yes (no red flags) |
| `confidence` | Float clamped to `[0, 1]` | Yes |

### Official `evaluate.py` Optimization
`FULL_CODE/config.py` (`hackathon_strict`), `FULL_CODE/cost_optimizer.py`, and `FULL_CODE/train.py` align directly with the evaluation rubric:
- **Per-Visit Cost:** `ABSTAIN` on unassessable or true emergency = `0` (`1.5` on Levels 3–5); true emergency caught as `1` or `2` = `0`, missed (`3`–`5`) = **`20`**; non-emergency under-triage = `2 × (p − t)`; over-triage = `min(4, t − p)`; exact match = `0`.
- **Primary Score (`−0.6` to `1.0`):**
  $$\text{primary\_score} = 0.6 \times \text{normalised\_safety\_score} + 0.2 \times \text{emergency\_recall} + 0.1 \times \text{department\_accuracy} + 0.1 \times \text{red\_flag\_micro\_F1}$$
  where `normalised_safety_score = clip(1 − total_cost / reference_cost, −1, 1)` against an always-Level-4 reference, `emergency_recall` counts `1`, `2`, or `ABSTAIN` on true emergencies as caught, `department_accuracy` evaluates non-abstained assessable visits, and `train.py` tunes `rf_thresholds` directly for out-of-fold `red_flag_micro_F1`.

---

## 5. How to Run Tests

Run the framework-independent test suite:
```powershell
pytest -v FULL_CODE/tests/test_safety.py
```

The **13 automated checks** verify: °F→°C conversion and typo filtering; inverted BP swaps; hypoxia L1/L2 overrides; pregnancy hypertension `OR` logic (`SBP ≥ 160` or `DBP ≥ 110`); febrile infants `<3m` (`RF_HIGH_FEVER_INFANT`); paediatric heart-rate protection; Layer 0 zero-vital crash bypass (`unconscious, not breathing` → Level 1); multilingual negation safety; GRBS hypoglycemia/hyperglycemia cutoffs; dual-mode cost divergence; exact `evaluate.py` cost & `primary_score` math; `StackedClinicalEnsemble` probability normalization; and full `H1_predictions.csv` format compliance (confirming empty `department` strictly on `ABSTAIN` rows).

---

## 6. AI Usage, Originality & Licences

- **In-Application ML Models:** 100% locally trained open-source `scikit-learn` models (`LogisticRegression`, Platt-calibrated `LinearSVC`, `HistGradientBoostingClassifier`, `OneVsRestClassifier`). No external APIs, cloud LLMs, or online agents are used.
- **Coding Assistants Used:** **Google Gemini** and **GitHub Copilot** (in VS Code) assisted with modular refactoring, unit/format test scaffolding, Streamlit UI styling, and documentation drafting. All code was reviewed and verified locally by the team.
- **Originality & Starter Code:** All code in `FULL_CODE/` was written specifically for this hackathon by **[Team ID / Team Name / Team Members]**. No code from prior projects, past hackathons, or other teams was reused; no external starter templates or third-party code snippets were copied. Clinical cutoffs implement public clinical guidelines (RCP NEWS2 partial criteria, qSOFA, Shock Index, PALS hypotension formulas).
- **Open-Source Libraries & Licences:** `pandas` (BSD-3-Clause), `numpy` (BSD-3-Clause), `scipy` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `joblib` (BSD-3-Clause), `streamlit` (Apache-2.0), `pytest` (MIT).

---

## 7. Limitations & Known Issues

1. **Training Data Ceiling:** Predictive performance on real hospital populations depends on training dataset diversity; clinical deployment requires physician-labeled EHR records and prospective validation.
2. **Human-in-the-Loop Only:** Every priority level and printed token slip requires triage nurse confirmation.
3. **Single-Point Vitals:** The schema captures point-in-time intake vitals without longitudinal patient baselines or a supplemental O2 flag (omitted from `news2_partial_score`).
4. **Session-State Desk Counters:** Dashboard token counters live in local Streamlit session state for lightweight offline demos; multi-desk hospital rollout would require persistent local SQLite/PostgreSQL storage with audit logging.
