"""
Central configuration for Arundhati Hospital & Medical College — OPD Triage Assistant.
Single source of truth for paths, vital bounds, critical vital rules, and cost matrices.
"""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
SUBMISSION_DIR = PROJECT_ROOT / "submission"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

EMERGENCY_DEPT = "Emergency/Casualty"
ABSTAIN_DEPT = "Immediate Nurse Assessment"

# Fallback global threshold if per-class rf_thresholds are missing from bundle
RED_FLAG_THRESHOLD = 0.25

# Wide physiological bounds applied AFTER °F -> °C conversion so real emergencies are preserved
VITAL_BOUNDS = {
    "bp_systolic": (30.0, 300.0),
    "bp_diastolic": (20.0, 200.0),
    "pulse_bpm": (20.0, 260.0),
    "temp_c": (28.0, 45.0),
    "spo2_pct": (30.0, 100.0),
    "resp_rate": (2.0, 80.0),
    "blood_glucose_mgdl": (10.0, 1200.0),
    "pain_score": (0.0, 10.0),
}

# Critical-vital escalation thresholds (Section 8 + bedside extensions)
CRITICAL_VITALS = {
    "spo2_l1": 85.0,
    "spo2_l2": 92.0,
    "adult_sbp_l1": 80.0,
    "adult_sbp_low_l2": 90.0,
    "adult_sbp_high_l2": 220.0,
    "adult_dbp_high_l2": 120.0,
    "preg_sbp_l2": 160.0,
    "preg_dbp_l2": 110.0,
    "adult_hr_high_l1": 150.0,
    "adult_hr_low_l1": 35.0,
    "adult_hr_high_l2": 131.0,
    "adult_hr_low_l2": 40.0,
    "infant_temp_high_l2": 38.0,
    "infant_temp_low_l2": 36.0,
    "temp_hypothermia_l1": 32.0,
    "temp_extreme_high_l2": 40.5,
    "temp_extreme_low_l2": 34.0,
    "rr_crit_low_l1": 8.0,
    "rr_crit_high_l1": 35.0,
    "rr_high_l2": 25.0,
    "grbs_crit_low_l1": 54.0,
    "grbs_low_l2": 70.0,
    "grbs_high_l2": 400.0,
    "severe_pain_l2": 9.0,
    "shock_index_l1": 1.5,
    "shock_index_l2": 1.2,
    "news2_high_l2": 7.0,
    "qsofa_high_l2": 2.0,
}

# Action space: ["1", "2", "3", "4", "5", "ABSTAIN"]
# Rows = true clinical state [L1, L2, L3, L4, L5, UNASSESSABLE]
# Cols = predicted action   [L1, L2, L3, L4, L5, ABSTAIN]
COSTS = {
    "real_world": np.array([
        [0.0,  6.0, 18.0, 30.0, 45.0, 10.0],  # True L1
        [1.0,  0.0,  8.0, 16.0, 28.0,  4.5],  # True L2
        [4.0,  1.5,  0.0,  4.0, 10.0,  3.0],  # True L3
        [8.0,  3.5,  1.5,  0.0,  2.0,  2.5],  # True L4
        [12.0, 5.0,  2.5,  1.0,  0.0,  2.0],  # True L5
        [5.0,  3.5,  4.0,  5.0,  6.0,  0.0],  # True Unassessable
    ], dtype=float),
    "hackathon_strict": np.array([
        [0.0, 20.0, 20.0, 20.0, 20.0,  6.0],  # True L1
        [1.0,  0.0, 20.0, 20.0, 20.0,  6.0],  # True L2
        [1.0,  1.0,  0.0,  4.0,  6.0,  3.0],  # True L3
        [1.0,  1.0,  1.0,  0.0,  2.0,  2.5],  # True L4
        [1.0,  1.0,  1.0,  1.0,  0.0,  2.0],  # True L5
        [4.0,  4.0,  4.0,  4.0,  4.0,  0.0],  # True Unassessable
    ], dtype=float),
}
