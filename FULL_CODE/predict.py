"""
Validated batch inference CLI producing exact 5-column submission CSV:
  visit_id, triage_level, department, red_flags, confidence
"""
import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import ABSTAIN_DEPT, DATA_DIR, EMERGENCY_DEPT, MODEL_DIR, RED_FLAG_THRESHOLD, SUBMISSION_DIR
from vitals import clean_vitals
from escalation import check_hard_escalation
from cost_optimizer import align_5_probs, choose_optimal_action


def _get_unassess_prob(assess_clf, X) -> np.ndarray:
    probs = assess_clf.predict_proba(X)
    classes = list(getattr(assess_clf, "classes_", [0, 1]))
    if 1 in classes:
        return probs[:, classes.index(1)]
    return np.zeros(X.shape[0], dtype=float)


def predict_batch(
    input_path: Path,
    out_path: Path,
    model_path: Path = MODEL_DIR / "triage_bundle.joblib",
    mode: str = "real_world",
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    bundle = joblib.load(model_path)

    cleaned = clean_vitals(df)
    X = bundle["feature_extractor"].transform(cleaned)

    raw_lvl_probs = bundle["triage_clf"].predict_proba(X)
    t_classes = bundle.get("triage_classes", [str(c) for c in bundle["triage_clf"].classes_])
    lvl_probs = align_5_probs(raw_lvl_probs, t_classes)

    p_unassess = _get_unassess_prob(bundle["assess_clf"], X)
    actions, confs = choose_optimal_action(lvl_probs, p_unassess, mode=mode)
    dept_preds = bundle["dept_clf"].predict(X)

    rf_clf = bundle.get("rf_clf")
    rf_mlb = bundle.get("rf_mlb")
    rf_classes = list(rf_mlb.classes_) if rf_mlb is not None else []
    allowed_rfs = set(str(c) for c in rf_classes) if rf_classes else None
    rf_thresholds = bundle.get("rf_thresholds")
    rf_probs = rf_clf.predict_proba(X) if (rf_clf is not None and len(rf_classes) > 0) else None

    rows = []
    for i in range(len(df)):
        visit_id = df.iloc[i]["visit_id"] if "visit_id" in df.columns else f"ROW-{i}"
        lvl = actions[i]
        conf = float(confs[i])
        dept = str(dept_preds[i])

        forced_lvl, _, forced_rfs = check_hard_escalation(cleaned.iloc[i], allowed_rfs=allowed_rfs)
        detected_rfs = []
        if rf_probs is not None:
            for j, code in enumerate(rf_classes):
                thr = float(rf_thresholds[j]) if (rf_thresholds is not None and len(rf_thresholds) == len(rf_classes)) else RED_FLAG_THRESHOLD
                if rf_probs[i, j] >= thr:
                    detected_rfs.append(str(code))
        for rf in forced_rfs:
            if rf not in detected_rfs:
                detected_rfs.append(rf)

        if forced_lvl is not None:
            if lvl == "ABSTAIN" or int(lvl) > forced_lvl:
                lvl = str(forced_lvl)
                conf = max(conf, 0.99)

        if lvl in ("1", "2"):
            dept = EMERGENCY_DEPT
        elif lvl == "ABSTAIN":
            dept = ABSTAIN_DEPT

        rows.append({
            "visit_id": visit_id,
            "triage_level": lvl,
            "department": dept,
            "red_flags": ";".join(sorted(set(detected_rfs))),
            "confidence": round(conf, 4),
        })

    out_df = pd.DataFrame(rows, columns=["visit_id", "triage_level", "department", "red_flags", "confidence"])
    assert len(out_df) == len(df), "Prediction row count mismatch"
    assert out_df["visit_id"].is_unique, "Duplicate visit_id found in output"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} predictions to {out_path} (mode={mode})")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch OPD triage inference.")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "intake_test.csv")
    parser.add_argument("--out", type=Path, default=SUBMISSION_DIR / "H1_predictions.csv")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "triage_bundle.joblib")
    parser.add_argument("--mode", choices=["real_world", "hackathon_strict"], default="real_world")
    args = parser.parse_args()
    predict_batch(args.input, args.out, model_path=args.model, mode=args.mode)


if __name__ == "__main__":
    main()
