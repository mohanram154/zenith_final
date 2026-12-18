import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import DATA_DIR, EMERGENCY_DEPT, MODEL_DIR, RED_FLAG_THRESHOLD, SUBMISSION_DIR
from vitals import clean_vitals
from escalation import check_hard_escalation
from cost_optimizer import align_5_probs, choose_optimal_action

VALID_LEVELS = {"1", "2", "3", "4", "5", "ABSTAIN"}


def _load_valid_values(csv_path: Path, preferred_cols: tuple[str, ...]) -> list[str]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    col = next((c for c in preferred_cols if c in df.columns), df.columns[0])
    return [str(x).strip() for x in df[col].dropna() if str(x).strip()]


def _get_unassess_prob(assess_clf, X) -> np.ndarray:
    probs = assess_clf.predict_proba(X)
    classes = list(getattr(assess_clf, "classes_", [0, 1]))
    return probs[:, classes.index(1)] if 1 in classes else np.zeros(X.shape[0], dtype=float)


def predict_batch(
    input_path: Path,
    out_path: Path,
    model_path: Path = MODEL_DIR / "triage_bundle.joblib",
    mode: str = "hackathon_strict",
    data_dir: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    bundle = joblib.load(model_path)

    ref_dir = data_dir if data_dir is not None else input_path.parent
    valid_depts = _load_valid_values(ref_dir / "departments.csv", ("department", "department_name", "name"))
    if not valid_depts and ref_dir != DATA_DIR:
        valid_depts = _load_valid_values(DATA_DIR / "departments.csv", ("department", "department_name", "name"))
    dept_lookup = {d.lower(): d for d in valid_depts}
    fallback_dept = dept_lookup.get("general medicine", valid_depts[0] if valid_depts else "General Medicine")
    emg_dept = dept_lookup.get(EMERGENCY_DEPT.lower(), EMERGENCY_DEPT)

    official_rfs = _load_valid_values(ref_dir / "red_flag_codes.csv", ("code", "red_flag_code", "red_flag"))
    if not official_rfs and ref_dir != DATA_DIR:
        official_rfs = _load_valid_values(DATA_DIR / "red_flag_codes.csv", ("code", "red_flag_code", "red_flag"))

    rf_mlb = bundle.get("rf_mlb")
    rf_classes = list(rf_mlb.classes_) if rf_mlb is not None else []
    allowed_rfs = set(official_rfs) if official_rfs else (set(str(c) for c in rf_classes) if rf_classes else None)

    cleaned = clean_vitals(df)
    X = bundle["feature_extractor"].transform(cleaned)

    raw_lvl_probs = bundle["triage_clf"].predict_proba(X)
    t_classes = bundle.get("triage_classes", [str(c) for c in bundle["triage_clf"].classes_])
    lvl_probs = align_5_probs(raw_lvl_probs, t_classes)

    p_unassess = _get_unassess_prob(bundle["assess_clf"], X)
    actions, confs = choose_optimal_action(lvl_probs, p_unassess, mode=mode)
    dept_preds = bundle["dept_clf"].predict(X)

    rf_clf = bundle.get("rf_clf")
    rf_thresholds = bundle.get("rf_thresholds")
    rf_probs = rf_clf.predict_proba(X) if (rf_clf is not None and len(rf_classes) > 0) else None

    rows = []
    for i in range(len(df)):
        visit_id = str(df.iloc[i]["visit_id"]).strip()
        lvl = str(actions[i]).strip().upper()
        conf = float(np.clip(confs[i], 0.0, 1.0))
        dept = str(dept_preds[i]).strip()

        forced_lvl, _, forced_rfs = check_hard_escalation(cleaned.iloc[i], allowed_rfs=allowed_rfs)

        detected_rfs = []
        if rf_probs is not None:
            for j, code in enumerate(rf_classes):
                code_str = str(code).strip()
                if allowed_rfs is not None and code_str not in allowed_rfs:
                    continue
                thr = float(rf_thresholds[j]) if (rf_thresholds is not None and len(rf_thresholds) == len(rf_classes)) else RED_FLAG_THRESHOLD
                if rf_probs[i, j] >= thr:
                    detected_rfs.append(code_str)
        for rf in forced_rfs:
            if allowed_rfs is None or rf in allowed_rfs:
                detected_rfs.append(rf)

        if forced_lvl is not None and (lvl == "ABSTAIN" or int(lvl) > forced_lvl):
            lvl = str(forced_lvl)
            conf = max(conf, 0.99)

        if lvl == "ABSTAIN":
            dept = ""
        elif lvl in ("1", "2"):
            dept = emg_dept
        elif dept_lookup:
            dept = dept_lookup.get(dept.lower(), fallback_dept)

        rows.append({
            "visit_id": visit_id,
            "triage_level": lvl,
            "department": dept,
            "red_flags": ";".join(sorted(set(detected_rfs))),
            "confidence": round(conf, 4),
        })

    out_df = pd.DataFrame(rows, columns=["visit_id", "triage_level", "department", "red_flags", "confidence"])

    expected_ids = df["visit_id"].astype(str).str.strip()
    assert len(out_df) == len(df), "Row count mismatch with intake_test.csv"
    assert (out_df["visit_id"] != "").all() and out_df["visit_id"].is_unique, "Empty or duplicate visit_id"
    assert set(out_df["visit_id"]) == set(expected_ids), "visit_id set mismatch"
    assert out_df["triage_level"].isin(VALID_LEVELS).all(), "Invalid triage_level"
    non_abstain = out_df["triage_level"] != "ABSTAIN"
    assert (out_df.loc[non_abstain, "department"] != "").all(), "Empty department on non-ABSTAIN row"
    assert (out_df.loc[~non_abstain, "department"] == "").all(), "Non-empty department on ABSTAIN row"
    if dept_lookup:
        bad_depts = set(out_df.loc[non_abstain, "department"].str.lower()) - set(dept_lookup.keys())
        assert not bad_depts, f"Invalid department names: {bad_depts}"
    if allowed_rfs is not None:
        for cell in out_df["red_flags"]:
            if cell:
                bad_rfs = set(cell.split(";")) - allowed_rfs
                assert not bad_rfs, f"Invalid red_flag codes: {bad_rfs}"
    assert out_df["confidence"].between(0.0, 1.0).all(), "Confidence out of [0, 1]"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"PASSED all submission format checks. Wrote {len(out_df)} rows to {out_path} (mode={mode})")
    print(out_df["triage_level"].value_counts().to_string())
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DATA_DIR / "intake_test.csv")
    parser.add_argument("--out", type=Path, default=SUBMISSION_DIR / "H1_predictions.csv")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "triage_bundle.joblib")
    parser.add_argument("--mode", choices=["hackathon_strict", "real_world"], default="hackathon_strict")
    args = parser.parse_args()
    predict_batch(args.input, args.out, model_path=args.model, mode=args.mode)


if __name__ == "__main__":
    main()
