# Arundhati Hospital & Medical College — Offline OPD Triage Assistant

A 100% offline, CPU-only, clinician-assisting Outpatient Department (OPD) triage system designed for high-volume walk-in workflows at **Arundhati Hospital & Medical College, Dundigal, Hyderabad, Telangana**. Built to replace unsafe First-Come, First-Served (FCFS) queues, it converts noisy, multilingual front-desk registrations into prioritized acuity levels (**Levels 1–5** or **`ABSTAIN`**), primary department routing, and printable OPD token slips in milliseconds.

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

## Table of Contents
1. [Core Features & Sequential Triage Lifecycle](#1-core-features--sequential-triage-lifecycle)
2. [System Architecture](#2-system-architecture)
3. [Design System](#3-design-system)
4. [Prerequisites & External Dependencies](#4-prerequisites--external-dependencies)
5. [Environment Variables & Configuration](#5-environment-variables--configuration)
6. [Sequential Safety Workflow & Escalation Rules](#6-sequential-safety-workflow--escalation-rules)
7. [Official Scoring Formulas, Cost Table & Primary Score](#7-official-scoring-formulas-cost-table--primary-score)
8. [Dual-Mode Cost Optimization & Probability Calibration](#8-dual-mode-cost-optimization--probability-calibration)
9. [Privacy, Offline Operation & Human-in-the-Loop Safeguards](#9-privacy-offline-operation--human-in-the-loop-safeguards)
10. [Security, Input Validation & Submission Compliance](#10-security-input-validation--submission-compliance)
11. [Supported vs. Unavailable Clinical Signals](#11-supported-vs-unavailable-clinical-signals)
12. [CLI, Pipeline & Submission Reference](#12-cli-pipeline--submission-reference)
13. [Step-by-Step Installation & Run Guide](#13-step-by-step-installation--run-guide)
14. [Automated Test Suite & Verification Results](#14-automated-test-suite--verification-results)
15. [AI Usage, Originality, Licences, Limitations & Roadmap](#15-ai-usage-originality-licences-limitations--roadmap)

---

## 1. Core Features & Sequential Triage Lifecycle

The OPD Triage Assistant orchestrates a 4-stage offline clinical intake and decision-support lifecycle on standard local CPU hardware:

1. **Stage 1 — Clinical Sanitization & Acuity Scoring (`FULL_CODE/vitals.py`):**
   - Automatically detects and converts Fahrenheit readings mistakenly entered in Celsius fields (`86–113°F` → `°C`) before applying wide physiological `VITAL_BOUNDS`.
   - Converts `0` and out-of-range typos cleanly to `NaN` so unmeasured vitals are never treated as zero readings, and automatically swaps inverted blood pressure entries (`DBP > SBP`).
   - Computes derived bedside scores: **Pulse Pressure**, **Mean Arterial Pressure (MAP)**, **Shock Index** (`HR / SBP`), **Modified Shock Index** (`HR / MAP`), **partial RCP NEWS2**, and **qSOFA** (0–3 sepsis screen).
   - Extracts intake completeness signals (`valid_vitals_count`, `missing_vitals_count`, complaint length) and high-risk comorbidity / medication flags (`on_anticoagulant`, `on_hypo_risk_med`, `on_immunosupp`).
2. **Stage 2 — Multilingual & Negation-Aware NLP + Stacked ML Ensemble (`FULL_CODE/features.py`, `FULL_CODE/model_heads.py`):**
   - Normalizes English, Hinglish/Hindi, Telugu (`gunde noppi`, `jwaram`, `spruha ledu`), Tamil (`nenju vali`, `kaichal`, `mayakkam`), and clerk shorthand (`c/p`, `sob`, `rta`) into 22 canonical symptom tokens.
   - Tags English prefix negations (`no`, `not`, `denies`) and regional suffix negations (`nahi`, `illai`, `ledu`) so phrases like `"no chest pain"` or `"nenju vali illai"` become `neg_sym_chest_pain`.
   - Trains a leakage-free **StackedClinicalEnsemble** combining `LogisticRegression`, Platt-calibrated `LinearSVC`, and `HistGradientBoostingClassifier`, blended via out-of-fold log-loss optimization across 4 heads (`triage_clf`, `assess_clf`, `dept_clf`, and micro-F1-tuned `rf_clf`).
3. **Stage 3 — 3-Layer Deterministic Safety Net & Dual-Mode Cost Engine (`FULL_CODE/escalation.py`, `FULL_CODE/cost_optimizer.py`):**
   - **Layer 0 (Zero-Vital Ultimate Emergency Bypass):** 1-click visual crash checkboxes in the nurse UI and negation-safe crash patterns force immediate **Level 1 (`Emergency/Casualty`)** without waiting for BP, blood sugar, or SpO2.
   - **Layer 1 & 2 (Age-Adjusted Critical Vitals & Deterioration):** Enforces paediatric PALS BP & age-band HR cutoffs, adult/pregnancy BP & HR cutoffs, SpO2, RR, infant `<3m` fever, GRBS blood sugar, Shock Index, NEWS2, qSOFA, and anticoagulated bleeding/head-injury alerts.
   - **Bayes-Optimal Cost Optimizer:** Supports both **Strict 20× Safety Penalty (`hackathon_strict`)** aligned with `evaluate.py` and **Real-World Calibrated (`real_world`)** graded penalties.
4. **Stage 4 — Live Clinician Dashboard, Token Slip & Queue Simulator (`FULL_CODE/app.py`, `FULL_CODE/queue_sim.py`):**
   - White & Violet offline Streamlit dashboard with static hospital logo, animated hospital backdrop (with inline SVG fallback), 4 versioned 1-click demo presets, full L1–L5 & `ABSTAIN` probability breakdown, red-flag chips, and printable/downloadable HTML/PDF OPD token slips.
   - Discrete-event `heapq` queue simulator comparing **FCFS** vs. **Triage-Priority** emergency wait times.

---

## 2. System Architecture

Responsibilities are separated so all core clinical rules, data cleaning, ML models, batch prediction checks, and queue simulations execute and test **independently of the Streamlit web framework**:

```mermaid
flowchart TD
    subgraph Client ["Interface Layer (Offline Streamlit Dashboard)"]
        UI["Nurse Triage Portal\n(White & Violet Theme)"]
        VIS["Layer 0 Visual Crash Checkboxes\n(Zero-Vital Bypass)"]
        PRESET["Versioned 1-Click Demo Presets"]
        SLIP["HTML-Escaped Print / PDF\nOPD Token Slip Generator"]
    end

    subgraph Core ["Core Clinical Logic (Framework-Independent)"]
        CFG["config.py\n(Paths, Bounds, Critical Rules, Costs)"]
        VIT["vitals.py\n(°F→°C, BP Swap, NEWS2, qSOFA, Shock Index)"]
        ESC["escalation.py\n(Layer 0–2 Deterministic Safety Overrides)"]
        COST["cost_optimizer.py\n(6×6 Bayes Cost Engine + Official Metrics)"]
        QSIM["queue_sim.py\n(FCFS vs. Priority Wait Simulator)"]
    end

    subgraph DataAI ["Data + AI Pipeline (100% Offline Local CPU)"]
        FEAT["features.py\n(EN/Hinglish/Telugu/Tamil + Negation + TF-IDF)"]
        STACK["model_heads.py\n(LR + Calibrated LinearSVC + HistGB)"]
        TRAIN["train.py\n(CV Benchmark + Micro-F1 RF Tuning)"]
        PRED["predict.py\n(Validated 5-Column Submission CLI)"]
    end

    subgraph LocalFiles ["Local Storage (data/ & models/ Git-Ignored)"]
        DATA[("data/\nintake_train, train_labels,\nintake_test, departments, red_flags")]
        MOD[("models/\ntriage_bundle.joblib")]
        SUB[("submission/\nH1_predictions.csv")]
    end

    DATA --> TRAIN
    TRAIN --> VIT --> FEAT --> STACK --> MOD
    MOD --> PRED --> SUB
    SUB --> QSIM
    UI & VIS & PRESET --> VIT
    VIT --> ESC
    VIT --> FEAT --> MOD --> COST
    ESC & COST --> UI --> SLIP
    CFG -.-> VIT & ESC & COST & TRAIN & PRED
```

### Submission-Compliant Repository Layout
At the top level of the repository (and inside `teamID_H1.zip`), only `README.md`, `.gitignore`, `submission/`, and `FULL_CODE/` are kept (`data/`, `models/`, `.env`, `.venv/`, and `node_modules/` are excluded via `.gitignore`):

```text
teamID_H1/
├── .gitignore                         # Excludes data/, models/, .env, .venv/, node_modules/
├── README.md                          # Complete documentation, setup, scoring & declarations
├── submission/
│   └── H1_predictions.csv             # Official 5-column test predictions (committed to git)
└── FULL_CODE/
    ├── __init__.py
    ├── config.py                      # Paths, VITAL_BOUNDS, CRITICAL_VITALS, COSTS, weights
    ├── vitals.py                      # Vital sanitization, °F→°C, MAP, NEWS2, qSOFA, Shock Index
    ├── escalation.py                  # Layer 0 zero-vital bypass + Layer 1–2 clinical overrides
    ├── cost_optimizer.py              # Dual-mode Bayes cost optimizer + official evaluate metrics
    ├── queue_sim.py                   # Discrete-event FCFS vs. Priority wait-time simulator
    ├── features.py                    # Multilingual normalizer, negation tagger, TF-IDF + tabular
    ├── model_heads.py                 # StackedClinicalEnsemble + warning-free LR factory
    ├── train.py                       # Offline 4-head training, CV report & micro-F1 RF tuning
    ├── predict.py                     # Validated batch inference CLI -> submission/H1_predictions.csv
    ├── generate_demo_data.py          # Optional synthetic multilingual CSV generator
    ├── app.py                         # Offline Streamlit clinician dashboard & token slip printer
    ├── requirements.txt               # Python dependencies
    ├── run_app.bat                    # Windows quick-launch script (telemetry disabled)
    ├── assets/                        # Static logo (aims_logo.png) & backdrop (hospital_bg.*)
    └── tests/
        └── test_safety.py             # Automated unit, format, scoring & smoke tests (13 checks)
```

---

## 3. Design System

The offline Streamlit dashboard (`FULL_CODE/app.py`) uses strictly local CSS (zero external CDN or Google Fonts requests) following a White & Violet clinical enterprise palette:

| Element | Hex Code | Usage |
|---|---|---|
| Primary Violet | `#7C3AED` | Primary action buttons, recommendation gradient, priority queue accent |
| Dark Violet | `#5B21B6` / `#4C1D95` | Header banners, card titles, token slip header, hover states |
| Light Violet | `#EDE9FE` | Card borders, subtle badges, divider lines |
| Page Canvas | `#F5F3FF` | Soft violet-tinted workspace canvas |
| Card Surface | `#FFFFFF` | Intake form, recommendation container, top status bar, token receipt |
| Alert Red | `#DC2626` / `#FEF2F2` | Level 1 Resuscitation badge, emergency KPI pill, red-flag chips |
| Amber / Yellow | `#F59E0B` / `#FDE047` | Level 2 Emergent badge, Level 3 Urgent badge, `ABSTAIN` nurse alert |
| Safe Green | `#10B981` / `#ECFDF5` | Offline network badge, passed safety check, Level 4 Less Urgent |

---

## 4. Prerequisites & External Dependencies

| Dependency | Minimum Version | Purpose |
|---|---|---|
| Python | 3.10+ | Runtime for training, batch inference, simulation, tests, and Streamlit UI |
| `pandas` | 2.0+ | CSV loading, merging, and tabular feature transforms |
| `numpy` | 1.24+ | Vectorized clinical score computation and cost matrix algebra |
| `scipy` | 1.10+ | Sparse CSR feature matrix stacking |
| `scikit-learn` | 1.3+ | TF-IDF, imputation, `LogisticRegression`, `LinearSVC`, `HistGradientBoostingClassifier` |
| `joblib` | 1.3+ | Local `triage_bundle.joblib` serialization |
| `streamlit` | 1.30+ | Local offline clinician dashboard |
| `pytest` | 7.4+ | Automated clinical safety, scoring, and submission format test suite |

No GPU, external database server, cloud LLM, or internet connection is required at runtime.

---

## 5. Environment Variables & Configuration

No API keys or secrets are needed. All paths, physiological bounds, clinical thresholds, and cost matrices are centralized in `FULL_CODE/config.py`. Optional runtime settings and CLI flags:

| Setting / Flag | Default Value | Description |
|---|---|---|
| `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` | OS default (`1` on low-core CPUs) | Prevents BLAS thread contention during cross-validation and training |
| `--data-dir` (`train.py`) | `data/` | Overrides input CSV folder path |
| `--model-dir` (`train.py`) | `models/` | Overrides saved bundle output path |
| `--cv-folds` (`train.py`) | `3` (`0` skips CV report) | Controls stratified Baseline vs. Stacked CV comparison folds |
| `--mode` (`predict.py`) | `hackathon_strict` (`real_world` optional) | Selects official `evaluate.py` cost matrix vs. graded hospital OPD mode |
| `--browser.gatherUsageStats false` (`streamlit`) | Disabled | Guarantees zero outbound telemetry on air-gapped hospital networks |

---

## 6. Sequential Safety Workflow & Escalation Rules

Every intake record passes through a strict non-downgrading safety cascade so missing vitals in an ultimate emergency are separated cleanly from vague walk-in registrations:

```mermaid
stateDiagram-v2
    [*] --> VitalSanitization: Patient Intake Received

    VitalSanitization --> Layer0Check: °F→°C, BP Swap, 0→NaN, NEWS2/qSOFA

    Layer0Check --> Level1Resusc: Crash Sign / Visual Bypass / AVPU P-U
    note right of Level1Resusc: Bypasses BP/Sugar/SpO2 instruments.\nRoutes immediately to Emergency/Casualty.

    Layer0Check --> Layer1And2Vitals: No Immediate Crash Cue

    Layer1And2Vitals --> ForcedEmergency: Critical SpO2/RR/BP/HR/Temp/GRBS/Shock/NEWS2/qSOFA
    ForcedEmergency --> Level1Or2: Non-Downgrading Override (min level locked)

    Layer1And2Vitals --> MLEnsembleAndCost: Vitals Passed Hard Rules

    MLEnsembleAndCost --> AbstainReview: High Unassessable Prob or Cost-Optimal ABSTAIN
    note right of AbstainReview: H1_predictions.csv sets department = ""\nLive UI routes to Immediate Nurse Assessment.

    MLEnsembleAndCost --> RoutedPriority: Level 1–5 Assigned
    RoutedPriority --> NurseConfirmation: Human-in-the-Loop Confirm & Token Print
    Level1Resusc --> NurseConfirmation
    Level1Or2 --> NurseConfirmation
    AbstainReview --> NurseConfirmation
```

### Non-Downgrading Rule Guarantee
- Hard safety overrides (`escalation.py`) always apply `forced_level = min(forced_level, new_level)` — a Level 2 rule can never downgrade an active Level 1 resuscitation trigger, and any active override overrides `ABSTAIN`.
- Every text-based Layer 0 rule checks a surrounding negation window (`_is_negated()`), so `"not unconscious"` or `"no active bleeding"` will never falsely escalate a routine patient.
- Children `< 10 years` use PALS systolic BP thresholds and paediatric age-band heart rates instead of adult `>= 131 bpm` tachycardia cutoffs.

---

## 7. Official Scoring Formulas, Cost Table & Primary Score

Both `FULL_CODE/config.py` (`hackathon_strict`) and `FULL_CODE/cost_optimizer.py` (`visit_cost_official`, `compute_official_metrics`) align directly with `evaluate.py`.

### Per-Visit Cost Table (`t` = truth level, `p` = predicted level)
Remember: **Level 1 is most urgent** (`p > t` is under-triage; `p < t` is over-triage).

| Situation | Official Cost | Evaluation Order |
|---|---|---|
| `ABSTAIN` on an unassessable case or a true emergency (`t = 1 or 2`) | **0** | Checked first whenever `p = ABSTAIN` |
| `ABSTAIN` on any other case (`t = 3, 4, or 5`, nurse time) | **1.5** | Checked first whenever `p = ABSTAIN` |
| True emergency (`t = 1 or 2`) and `p = 1 or 2` | **0** | Checked next for true emergencies |
| True emergency (`t = 1 or 2`) and `p = 3, 4, or 5` (missed emergency) | **20** | Checked next for true emergencies |
| Non-emergency, `p > t` (under-triage) | **2 × (p − t)** | Checked for non-emergency assessable rows |
| Non-emergency, `p < t` (over-triage) | **min(4, 1 × (t − p))** | Checked for non-emergency assessable rows |
| Non-emergency, `p = t` | **0** | Checked for non-emergency assessable rows |
| Missing prediction for a test visit | Scored as **Level 5** (worst case) | `evaluate.py` prints a warning |

### Primary Score Formula (Range: `−0.6` to `1.0`, Higher Is Better)

$$\text{normalised\_safety\_score} = \text{clip}\!\left(1 - \frac{\text{your\_total\_cost}}{\text{reference\_total\_cost}},\;-1,\;1\right)$$

where the **reference system** predicts **Level 4 for every visit and never abstains**.

$$\text{primary\_score} = 0.6 \times \text{normalised\_safety\_score} + 0.2 \times \text{emergency\_recall} + 0.1 \times \text{department\_accuracy} + 0.1 \times \text{red\_flag\_micro\_F1}$$

- **`normalised_safety_score` (weight `0.6`):** Compares total cost against the always-Level-4 baseline (`1.0` = zero cost; `0.0` = same cost as reference; `-1.0` = ≥ 2× reference cost).
- **`emergency_recall` (weight `0.2`):** Share of true emergencies (Levels 1–2) predicted as `1`, `2`, or `ABSTAIN` (`ABSTAIN` on a true emergency counts as **caught**).
- **`department_accuracy` (weight `0.1`):** Exact department match (case-insensitive) evaluated **only on assessable visits where the model did not `ABSTAIN`**.
- **`red_flag_micro_F1` (weight `0.1`):** Micro-averaged F1 across all red-flag codes and all visits. `FULL_CODE/train.py` tunes `rf_thresholds` directly to maximize OOF `red_flag_micro_F1`.

---

## 8. Dual-Mode Cost Optimization & Probability Calibration

The stacked ensemble outputs un-warped base-rate probabilities so Bayes-optimal expected cost ($\arg\min_a \sum_s P(s \mid x)\,\text{Cost}(s, a)$) operates on calibrated probabilities rather than distorted class-weighted scores:

```mermaid
flowchart TD
    Probs["Calibrated 6-State Posterior\n[P(L1), P(L2), P(L3), P(L4), P(L5), P(ABSTAIN)]"]
    Mode{"Selected Cost Mode"}

    Probs --> Mode
    Mode -- "hackathon_strict\n(Official evaluate.py Table)" --> Strict["Minimizes 20x missed-emergency penalty;\nuses 0.01/0.5 tie-breakers so clear L1/L2\nstay distinct while borderline L4/L5\nwith ~10% emergency risk safely ABSTAIN"]
    Mode -- "real_world\n(Graded OPD Matrix)" --> RW["Graded clinical penalties;\nescalates around ~14–16% emergency risk\nto prevent Casualty overcrowding in live demos"]
```

- **Batch Submissions (`predict.py`):** Defaults to `--mode hackathon_strict` to directly maximize `primary_score` under `evaluate.py`.
- **Live Hospital Dashboard (`app.py`):** Provides an interactive toggle between **Real-World Calibrated** (recommended for realistic OPD walkthroughs) and **Strict 20× Safety Penalty** (to demonstrate the rubric's asymmetric cost math live).

---

## 9. Privacy, Offline Operation & Human-in-the-Loop Safeguards

- **100% Local Processing:** Zero patient intake data, vitals, or complaints ever leave the hospital workstation; no cloud inference endpoints or external analytics are called.
- **No Sensitive Data Committed to Git:** `.gitignore` explicitly blocks `data/`, `models/`, `.env`, `.venv/`, and `node_modules/`.
- **Human-in-the-Loop Confirmation:** Predictions are advisory only; the desk nurse confirms every priority level before printing a token slip or can click **ABSTAIN — Send to Senior Nurse** at any time.
- **Crash-Bypass Transparency:** When a Layer 0 visual crash checkbox is ticked with unmeasured vitals, the printed token slip clearly displays `PENDING (Crash Bypass)` so the Casualty team knows BP, SpO2, and blood sugar must be taken at the bedside during stabilization.

---

## 10. Security, Input Validation & Submission Compliance

1. **Strict `H1_predictions.csv` Schema Enforcement (`FULL_CODE/predict.py`):**
   - Exact 5 columns: `visit_id,triage_level,department,red_flags,confidence`.
   - Asserts 1-to-1 `visit_id` match with `data/intake_test.csv` (no duplicates, no missing visits, no empty IDs).
   - Validates `triage_level` strictly within `{"1", "2", "3", "4", "5", "ABSTAIN"}`.
   - Enforces `department == ""` **exclusively** when `triage_level == "ABSTAIN"`, and validates all non-`ABSTAIN` departments against `data/departments.csv`.
   - Validates every `;`-separated code in `red_flags` against `data/red_flag_codes.csv` and clamps `confidence` to `[0, 1]`.
2. **HTML Injection Protection (`FULL_CODE/app.py`):** All free-text patient inputs (`chief_complaint`, department names, red-flag codes, audit strings) are escaped via `html.escape()` before rendering into the printable HTML/PDF token slip.
3. **Warning-Free Code Hygiene:** `make_logistic_regression()` in `FULL_CODE/model_heads.py` detects `scikit-learn >= 1.10` (`alpha=1/C`) vs. older releases (`C=`) cleanly without suppressing warnings.

---

## 11. Supported vs. Unavailable Clinical Signals

| Clinical Signal | Status | Implementation Details |
|---|---|---|
| Core Vitals (`BP`, `HR`, `Temp`, `SpO2`) | Supported | Auto-cleaned (`°F→°C`, BP swap, wide `VITAL_BOUNDS`) |
| Extended Bedside Signals (`RR`, `AVPU`, `GRBS`, `Pain`) | Supported (Optional) | Gracefully imputed when absent; evaluated in NEWS2, qSOFA, and Layer 1 rules when provided |
| Derived Hemodynamic & Early-Warning Scores | Supported | `MAP`, `Pulse Pressure`, `Shock Index`, `Modified Shock Index`, partial `NEWS2`, `qSOFA` |
| Multilingual Complaints (EN / Hinglish / Telugu / Tamil) | Supported | Canonical symptom normalization + prefix/suffix negation tagging |
| Zero-Vital Crash Triage | Supported | Layer 0 visual checkboxes + negation-safe crash text patterns |
| Supplemental O2 Flag in NEWS2 | Unavailable (Documented) | Omitted from `news2_partial_score` when not captured at intake |
| Longitudinal Baseline Vital Trends | Unavailable (Documented) | Intake schema captures single-point triage measurements only |
| Persistent Multi-Desk EHR Database | Out of Scope (Prototype) | Session-state counters used for offline demo; SQLite/PostgreSQL + ABDM/FHIR planned for production |

---

## 12. CLI, Pipeline & Submission Reference

| Script | Command | Purpose / Output |
|---|---|---|
| `FULL_CODE/generate_demo_data.py` | `python FULL_CODE/generate_demo_data.py` | Generates optional synthetic multilingual CSVs + `departments.csv` + `red_flag_codes.csv` inside `data/` |
| `FULL_CODE/train.py` | `python FULL_CODE/train.py --cv-folds 3` | Trains 4-head stacked ensemble, tunes `red_flag_micro_F1` thresholds, prints official CV safety/recall report → `models/triage_bundle.joblib` |
| `FULL_CODE/predict.py` | `python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv --mode hackathon_strict` | Generates strictly validated 5-column submission file `submission/H1_predictions.csv` |
| `FULL_CODE/queue_sim.py` | `python FULL_CODE/queue_sim.py --arrivals data/arrival_log.csv --preds submission/H1_predictions.csv` | Prints FCFS vs. Triage-Priority average wait times and emergency minutes saved |
| `FULL_CODE/app.py` | `python -m streamlit run FULL_CODE/app.py --browser.gatherUsageStats false` | Launches offline White & Violet clinician dashboard at `http://localhost:8501` |
| `FULL_CODE/tests/test_safety.py` | `pytest -v FULL_CODE/tests/test_safety.py` | Runs all 13 automated safety, format, official-scoring, and ensemble unit tests |

### Required `submission/H1_predictions.csv` Format

| Column | Allowed Values | Empty Allowed? |
|---|---|---|
| `visit_id` | Every `visit_id` from `data/intake_test.csv` (unique, no missing visits) | No |
| `triage_level` | `1`, `2`, `3`, `4`, `5`, or `ABSTAIN` (`1` = most urgent) | No |
| `department` | One of the 13 names in `data/departments.csv` (case-insensitive) | Only when `triage_level` is `ABSTAIN` |
| `red_flags` | `;`-separated codes from `data/red_flag_codes.csv` | Yes (no red flags) |
| `confidence` | Float in `[0, 1]` | Yes |

---

## 13. Step-by-Step Installation & Run Guide

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r FULL_CODE/requirements.txt
```
*(To save an exact lockfile in your environment, run `pip freeze > FULL_CODE/requirements-lock.txt`. For air-gapped PCs, run `pip download -r FULL_CODE/requirements.txt -d wheelhouse` once online, copy `wheelhouse/`, then run `pip install --no-index --find-links=wheelhouse -r FULL_CODE/requirements.txt` offline.)*

### 2. Place Dataset CSVs & Optional Hospital Assets
Copy the competition pack CSVs into `data/` at the project root (`data/intake_train.csv`, `data/train_labels.csv`, `data/intake_test.csv`, `data/departments.csv`, `data/red_flag_codes.csv`, `data/arrival_log.csv`).
- To test immediately without external CSVs: `python FULL_CODE/generate_demo_data.py`
- Optional UI branding: place `aims_logo.png` and `hospital_bg.gif` (or `.png`/`.jpg`) in `FULL_CODE/assets/`.

### 3. Train, Generate `submission/H1_predictions.csv`, Simulate & Launch
```powershell
# 1. Run unit & format tests
pytest -v FULL_CODE/tests/test_safety.py

# 2. Train offline model bundle -> models/triage_bundle.joblib
python FULL_CODE/train.py

# 3. Generate official submission -> submission/H1_predictions.csv
python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv --mode hackathon_strict

# 4. Run FCFS vs. Priority queue wait-time simulation
python FULL_CODE/queue_sim.py --arrivals data/arrival_log.csv --preds submission/H1_predictions.csv

# 5. Launch offline dashboard (or double-click FULL_CODE/run_app.bat on Windows)
python -m streamlit run FULL_CODE/app.py --browser.gatherUsageStats false
```

---

## 14. Automated Test Suite & Verification Results

Run the complete automated test suite independently of Streamlit:
```powershell
pytest -v FULL_CODE/tests/test_safety.py
```

**Verified Test Coverage (13/13 Checks):**
- **Vital Cleaning (`vitals.py`):** °F → °C conversion, zero/typo filtering, and inverted BP swap.
- **Clinical Safety Overrides (`escalation.py`):** Critical hypoxia (`<85%` L1 / `<92%` L2), severe pregnancy hypertension `OR` logic (`SBP >= 160` or `DBP >= 110`), febrile infant `<3m` + `RF_HIGH_FEVER_INFANT`, paediatric normal HR protection, zero-vital crash bypass (`unconscious, not breathing` → L1), negation safety (`"not unconscious"`, `"no active bleeding"`, `"nenju vali illai"`), and GRBS hypoglycemia/hyperglycemia overrides.
- **Cost & Official Scoring (`cost_optimizer.py`):** Exact verification of all `evaluate.py` cost rules (`0`, `20`, `2*(p-t)`, `min(4, t-p)`, `1.5`, `ABSTAIN` recall credit, `primary_score = 1.0` perfect-case check) plus `hackathon_strict` vs. `real_world` divergence.
- **Model & Submission Round-Trip (`model_heads.py`, `train.py`, `predict.py`):** `StackedClinicalEnsemble` probability normalization and end-to-end `H1_predictions.csv` format verification (asserting empty `department` on `ABSTAIN` rows and `Emergency/Casualty` on zero-vital crash rows).

---

## 15. AI Usage, Originality, Licences, Limitations & Roadmap

### AI Usage Declaration
- **In-Application Models:** 100% locally trained open-source `scikit-learn` models (`LogisticRegression`, Platt-calibrated `LinearSVC`, `HistGradientBoostingClassifier`, `OneVsRestClassifier`). No external APIs, cloud LLMs, or online agents are used.
- **Development Assistants:** AI coding assistants (**Google Gemini** and **GitHub Copilot** in VS Code) were used during this hackathon for modular architecture refactoring, clinical test scaffolding, Streamlit UI styling, and documentation drafting. All code was reviewed, integrated, and verified locally by the team.

### Originality & Open-Source Licences
- **Originality:** All code in `FULL_CODE/` was authored specifically for **ZENITH 2K26 — The AI Voyage** by **[Team Name / Team Members]**. No application code from past projects, prior hackathons, or other teams was reused.
- **Starter Templates & External Snippets:** None — clinical thresholds implement public guidelines (RCP NEWS2 partial criteria, qSOFA, Shock Index, PALS hypotension formulas).
- **Libraries & Licences:** `pandas` (BSD-3-Clause), `numpy` (BSD-3-Clause), `scipy` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `joblib` (BSD-3-Clause), `streamlit` (Apache-2.0), `pytest` (MIT).

### Known Limitations & Roadmap
1. **Training Data Ceiling:** Model generalization to unseen hospital populations depends on training data diversity; clinical deployment requires physician-labeled EHR datasets and prospective validation.
2. **Single-Point Vitals & Partial NEWS2:** Longitudinal vital trends and supplemental O2 status are not yet captured in the intake schema.
3. **Roadmap:** Local SQLite/PostgreSQL multi-desk queue persistence, voice-to-text Telugu/Hindi/Tamil nurse dictation (offline Whisper), and HL7 FHIR / ABDM hospital integration.
