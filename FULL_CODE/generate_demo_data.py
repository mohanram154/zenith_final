"""
Optional synthetic OPD dataset generator for instant offline testing when hackathon CSVs
are not yet copied into data/. Generates realistic multilingual (EN/Hinglish/Telugu/Tamil)
cases across Levels 1-5 and ABSTAIN.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from config import DATA_DIR


def generate_dataset(n_train: int = 300, n_test: int = 60, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rf_codes = [
        "RF_HYPOXIA",
        "RF_SHOCK",
        "RF_CHEST_PAIN",
        "RF_STROKE",
        "RF_SEIZURE",
        "RF_SEVERE_BLEED",
        "RF_HIGH_FEVER",
        "RF_HIGH_FEVER_INFANT",
        "RF_PREG_HTN",
        "RF_HYPOGLYCEMIA",
    ]
    pd.DataFrame({"code": rf_codes}).to_csv(DATA_DIR / "red_flag_codes.csv", index=False)

    def make_rows(n: int, prefix: str):
        intakes, labels = [], []
        for i in range(n):
            vid = f"{prefix}{i:04d}"
            bucket = i % 10
            if bucket == 0:  # Level 1 resuscitation
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(45, 82)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": "ambulance-referred",
                    "bp_systolic": int(rng.integers(68, 86)), "bp_diastolic": int(rng.integers(40, 56)),
                    "pulse_bpm": int(rng.integers(126, 152)), "temp_c": round(float(rng.uniform(36.2, 39.2)), 1),
                    "spo2_pct": int(rng.integers(76, 86)),
                    "chief_complaint": rng.choice([
                        "unconscious, not breathing, collapsed on road",
                        "heavy bleeding after road accident, behosh",
                        "severe breathless saans nahi aa rahi, cyanosis",
                    ]),
                    "known_conditions": rng.choice(["DM; HTN", "CAD; HTN", ""]),
                    "current_medications": rng.choice(["aspirin; clopidogrel", "insulin", ""]),
                })
                labels.append({"visit_id": vid, "triage_level": "1", "department": "Emergency/Casualty", "red_flags": "RF_HYPOXIA;RF_SHOCK"})
            elif bucket in (1, 2):  # Level 2 emergent
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(42, 78)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": rng.choice(["brought by family", "ambulance-referred"]),
                    "bp_systolic": int(rng.integers(135, 185)), "bp_diastolic": int(rng.integers(85, 110)),
                    "pulse_bpm": int(rng.integers(104, 134)), "temp_c": round(float(rng.uniform(36.6, 38.8)), 1),
                    "spo2_pct": int(rng.integers(88, 95)),
                    "chief_complaint": rng.choice([
                        "subah se chhati mein bhari dard aur pasina aa raha hai, ghabrahat",
                        "gunde noppi with sweating and shortness of breath",
                        "nenju vali with dizziness and sweating",
                        "face droop and slurred speech since 1 hour",
                    ]),
                    "known_conditions": rng.choice(["Diabetes; Hypertension", "HTN", "DM"]),
                    "current_medications": rng.choice(["metformin 500; amlodipine 5", "ecosprin 75", ""]),
                })
                labels.append({"visit_id": vid, "triage_level": "2", "department": "Emergency/Casualty", "red_flags": "RF_CHEST_PAIN"})
            elif bucket in (3, 4):  # Level 3 urgent
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(18, 60)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": "walk-in",
                    "bp_systolic": int(rng.integers(108, 134)), "bp_diastolic": int(rng.integers(70, 86)),
                    "pulse_bpm": int(rng.integers(88, 108)), "temp_c": round(float(rng.uniform(38.1, 39.6)), 1),
                    "spo2_pct": int(rng.integers(95, 99)),
                    "chief_complaint": rng.choice([
                        "3 din se tez bukhar hai, badan dard aur ulti",
                        "high fever jwaram with vomiting and pet dard",
                        "kaichal for 3 days with severe body ache and cough",
                    ]),
                    "known_conditions": rng.choice(["", "asthma", "diabetes"]),
                    "current_medications": rng.choice(["paracetamol", "", "metformin 500"]),
                })
                labels.append({"visit_id": vid, "triage_level": "3", "department": "General Medicine", "red_flags": "RF_HIGH_FEVER"})
            elif bucket in (5, 6):  # Level 4 less urgent
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(15, 55)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": "walk-in",
                    "bp_systolic": int(rng.integers(112, 130)), "bp_diastolic": int(rng.integers(72, 84)),
                    "pulse_bpm": int(rng.integers(72, 90)), "temp_c": round(float(rng.uniform(36.7, 37.6)), 1),
                    "spo2_pct": int(rng.integers(97, 100)),
                    "chief_complaint": rng.choice([
                        "mild cough and sore throat since 2 days",
                        "halka sir dard aur khansi",
                        "knee joint pain since 1 week",
                    ]),
                    "known_conditions": "", "current_medications": "",
                })
                labels.append({"visit_id": vid, "triage_level": "4", "department": rng.choice(["General Medicine", "ENT", "Orthopedics"]), "red_flags": ""})
            elif bucket in (7, 8):  # Level 5 non-urgent
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(20, 65)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": "walk-in",
                    "bp_systolic": int(rng.integers(116, 128)), "bp_diastolic": int(rng.integers(74, 82)),
                    "pulse_bpm": int(rng.integers(68, 82)), "temp_c": round(float(rng.uniform(36.5, 37.0)), 1),
                    "spo2_pct": int(rng.integers(98, 100)),
                    "chief_complaint": rng.choice([
                        "routine checkup and BP tablet refill",
                        "report dikhana hai, follow up",
                        "medical fitness certificate needed",
                    ]),
                    "known_conditions": rng.choice(["HTN", "DM", ""]),
                    "current_medications": rng.choice(["amlodipine 5mg", "metformin 500mg", ""]),
                })
                labels.append({"visit_id": vid, "triage_level": "5", "department": "General Medicine", "red_flags": ""})
            else:  # ABSTAIN (unassessable vague walk-in)
                intakes.append({
                    "visit_id": vid, "age_years": int(rng.integers(20, 50)), "age_months": None,
                    "sex": rng.choice(["M", "F"]), "pregnant": "N", "arrival_mode": "walk-in",
                    "bp_systolic": 0, "bp_diastolic": 0, "pulse_bpm": 0, "temp_c": 0.0, "spo2_pct": 0,
                    "chief_complaint": rng.choice(["doctor ko dikhana hai", "checkup", "not feeling well"]),
                    "known_conditions": "", "current_medications": "",
                })
                labels.append({"visit_id": vid, "triage_level": "ABSTAIN", "department": "", "red_flags": ""})
        return pd.DataFrame(intakes), pd.DataFrame(labels)

    tr_in, tr_lb = make_rows(n_train, "TR")
    te_in, _ = make_rows(n_test, "TE")
    tr_in.to_csv(DATA_DIR / "intake_train.csv", index=False)
    tr_lb.to_csv(DATA_DIR / "train_labels.csv", index=False)
    te_in.to_csv(DATA_DIR / "intake_test.csv", index=False)
    pd.DataFrame({
        "visit_id": te_in["visit_id"],
        "arrival_min": [round(i * 3.5, 1) for i in range(len(te_in))],
    }).to_csv(DATA_DIR / "arrival_log.csv", index=False)
    print(f"Generated demo CSVs in {DATA_DIR}: {len(tr_in)} train rows, {len(te_in)} test rows.")


if __name__ == "__main__":
    generate_dataset()
