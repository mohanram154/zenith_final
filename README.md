# Arundhati Hospital & Medical College — OPD Triage Assistant (Complete Project)

Offline, CPU-only clinician-assisting OPD triage decision support system (Human-in-the-Loop).

## Folder Structure
```text
Arundhati_OPD_Triage_Project/
├── .streamlit/
│   └── config.toml            # Offline Streamlit config & White/Violet theme
├── FULL_CODE/
│   ├── __init__.py
│   ├── config.py              # Paths, vital bounds, critical rules & dual cost matrices
│   ├── vitals.py              # Vital cleaning, °F->°C, NEWS2, qSOFA, Shock Index, MAP
│   ├── features.py            # Multilingual (EN/Hinglish/Telugu/Tamil) + negation NLP
│   ├── model_heads.py         # Stacked LR + Calibrated LinearSVC + HistGB ensemble
│   ├── cost_optimizer.py      # Dual-mode Bayes-optimal cost engine + risk breakdown
│   ├── escalation.py          # Layer 0 zero-vital bypass + Layer 1-2 clinical rules
│   ├── train.py               # Training + stratified CV benchmark + RF threshold tuning
│   ├── predict.py             # Validated batch inference CLI
│   ├── queue_sim.py           # Discrete-event FCFS vs Priority wait-time simulator
│   ├── generate_demo_data.py  # Optional synthetic dataset generator for quick testing
│   ├── app.py                 # Offline Streamlit dashboard + printable/downloadable slip
│   ├── assets/                # Place aims_logo.png & hospital_bg.gif/.png/.jpg here
│   └── tests/
│       └── test_safety.py     # Automated safety & model smoke tests
├── data/                      # Place intake_train.csv, train_labels.csv, etc. here
├── models/                    # Saves triage_bundle.joblib after running train.py
├── submission/                # Saves H1_predictions.csv after running predict.py
├── run_app.bat                # Windows 1-click launcher for Streamlit dashboard
├── requirements.txt
└── README.md
```

## Quick Start (Offline, CPU-Only)
1. Extract this ZIP archive into a folder and open it in VS Code.
2. Install dependencies inside your virtual environment:
   ```powershell
   pip install -r requirements.txt
   ```
3. Copy your dataset CSVs into `data/` (or run `python FULL_CODE/generate_demo_data.py` to create synthetic demo data for instant testing).
4. Copy your static logo (`aims_logo.png`) and hospital backdrop (`hospital_bg.gif` or `.png`/`.jpg`) into `FULL_CODE/assets/`.
5. Run tests, train the model, generate predictions, and launch the dashboard:
   ```powershell
   pytest FULL_CODE/tests/test_safety.py
   python FULL_CODE/train.py
   python FULL_CODE/predict.py --input data/intake_test.csv --out submission/H1_predictions.csv --mode real_world
   python -m streamlit run FULL_CODE/app.py --browser.gatherUsageStats false
   ```
   *(On Windows, you can also double-click `run_app.bat` after training to launch the dashboard.)*
