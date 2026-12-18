"""
Automated unit & smoke tests for vitals cleaning, safety overrides, zero-vital bypass,
negation handling, dual-mode cost math, and end-to-end stacked model round-trip.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

FULL_CODE_DIR = Path(__file__).resolve().parent.parent
if str(FULL_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(FULL_CODE_DIR))

from vitals import clean_vitals
from features import ClinicalFeatureExtractor, normalize_clinical_text
from model_heads import StackedClinicalEnsemble
from escalation import check_hard_escalation
from cost_optimizer import choose_optimal_action


def _row(**kwargs) -> pd.Series:
    base = {
        "age_years": 40,
        "age_months": None,
        "sex": "M",
        "pregnant": "N",
        "arrival_mode": "walk-in",
        "bp_systolic": 120,
        "bp_diastolic": 80,
        "pulse_bpm": 80,
        "temp_c": 37.0,
        "spo2_pct": 98,
        "resp_rate": None,
        "avpu": "A",
        "blood_glucose_mgdl": None,
        "pain_score": None,
        "chief_complaint": "mild cough",
        "known_conditions": "",
        "current_medications": "",
    }
    base.update(kwargs)
    return clean_vitals(pd.DataFrame([base])).iloc[0]


def test_fahrenheit_conversion_and_vital_cleaning():
    df = pd.DataFrame([{
        "age_years": 30,
        "bp_systolic": 0,
        "bp_diastolic": 0,
        "pulse_bpm": 90,
        "temp_c": 102.2,
        "spo2_pct": 999,
        "chief_complaint": "fever",
        "known_conditions": "",
        "current_medications": "",
    }])
    c = clean_vitals(df).iloc[0]
    assert pd.isna(c["bp_systolic"]) and pd.isna(c["bp_diastolic"])
    assert abs(c["temp_c"] - 39.0) < 0.2
    assert pd.isna(c["spo2_pct"])


def test_inverted_bp_swap():
    c = _row(bp_systolic=80, bp_diastolic=130)
    assert c["bp_systolic"] == 130.0
    assert c["bp_diastolic"] == 80.0


def test_critical_hypoxia_levels():
    lvl1, _, _ = check_hard_escalation(_row(spo2_pct=84))
    lvl2, _, _ = check_hard_escalation(_row(spo2_pct=90))
    assert lvl1 == 1
    assert lvl2 == 2


def test_pregnancy_severe_htn_or_logic():
    lvl, _, _ = check_hard_escalation(_row(sex="F", pregnant="Y", bp_systolic=142, bp_diastolic=112))
    assert lvl == 2


def test_febrile_infant_under_3_months():
    lvl, reasons, rfs = check_hard_escalation(_row(age_years=0, age_months=2, temp_c=38.4, pulse_bpm=140))
    assert lvl == 2
    assert any("Infant" in r for r in reasons)
    assert "RF_HIGH_FEVER_INFANT" in rfs


def test_paediatric_normal_hr_no_false_adult_alert():
    lvl, reasons, _ = check_hard_escalation(_row(age_years=2, bp_systolic=95, bp_diastolic=60, pulse_bpm=132, temp_c=37.0, spo2_pct=98))
    assert lvl is None, f"Unexpected override: {reasons}"


def test_zero_vital_crash_bypass_l1():
    c = _row(
        bp_systolic=None, bp_diastolic=None, pulse_bpm=None, temp_c=None, spo2_pct=None,
        avpu="UNKNOWN", chief_complaint="unconscious, not breathing",
    )
    lvl, reasons, _ = check_hard_escalation(c)
    assert lvl == 1
    assert any("Zero-Vital" in r for r in reasons)


def test_negation_safety_no_false_override():
    c = _row(chief_complaint="mild cold, not unconscious, no active bleeding, no chest pain")
    lvl, reasons, _ = check_hard_escalation(c)
    assert lvl is None, f"Negated text falsely escalated: {reasons}"
    norm = normalize_clinical_text("no chest pain")
    assert "neg_sym_chest_pain" in norm


def test_grbs_hypoglycemia_and_hyperglycemia():
    lvl_low, _, _ = check_hard_escalation(_row(blood_glucose_mgdl=45))
    lvl_hi, _, _ = check_hard_escalation(_row(blood_glucose_mgdl=450))
    assert lvl_low == 1
    assert lvl_hi == 2


def test_dual_mode_cost_optimizer():
    probs = np.array([[0.0, 0.071, 0.65, 0.279, 0.0]])
    pu = np.array([0.0])
    act_strict, _ = choose_optimal_action(probs, pu, mode="hackathon_strict")
    act_rw, _ = choose_optimal_action(probs, pu, mode="real_world")
    assert act_strict[0] == "2"
    assert act_rw[0] == "3"


def test_stacked_ensemble_smoke():
    rows = []
    labels = []
    for i in range(18):
        if i < 6:
            rows.append({"age_years": 62 + i, "bp_systolic": 88, "bp_diastolic": 58, "pulse_bpm": 122, "temp_c": 38.5, "spo2_pct": 89, "chief_complaint": "chest pain sweating breathless", "known_conditions": "diabetes", "current_medications": "aspirin"})
            labels.append("2")
        elif i < 12:
            rows.append({"age_years": 35 + i, "bp_systolic": 118, "bp_diastolic": 76, "pulse_bpm": 88, "temp_c": 38.2, "spo2_pct": 97, "chief_complaint": "high fever body pain vomiting", "known_conditions": "", "current_medications": ""})
            labels.append("3")
        else:
            rows.append({"age_years": 25 + i, "bp_systolic": 120, "bp_diastolic": 80, "pulse_bpm": 74, "temp_c": 36.8, "spo2_pct": 99, "chief_complaint": "routine checkup refill tablet", "known_conditions": "", "current_medications": ""})
            labels.append("5")
    df = clean_vitals(pd.DataFrame(rows))
    ext = ClinicalFeatureExtractor()
    X = ext.fit_transform(df)
    clf = StackedClinicalEnsemble(text_dim=ext.text_dim_, random_state=42)
    clf.fit(X, np.array(labels))
    probs = clf.predict_proba(X)
    assert probs.shape == (18, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
