"""
Offline training pipeline:
  1. Sanitizes vitals and builds multilingual, negation-aware sparse+dense features
  2. Runs stratified CV comparing Baseline LogisticRegression vs StackedClinicalEnsemble
  3. Fits calibrated 4-head ensemble + per-class F1-optimal red-flag thresholds
  4. Saves models/triage_bundle.joblib (backward-compatible with app.py and predict.py)
"""
import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import DATA_DIR, MODEL_DIR, RED_FLAG_THRESHOLD
from vitals import clean_vitals
from features import ClinicalFeatureExtractor
from model_heads import StackedClinicalEnsemble
from cost_optimizer import align_5_probs, choose_optimal_action


def _split_codes(val) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", "null", "n/a"):
        return []
    for sep in (";", "|", ","):
        if sep in s:
            return [tok.strip() for tok in s.split(sep) if tok.strip()]
    return [s]


def _load_known_rf_codes(data_dir: Path) -> list[str] | None:
    rf_path = data_dir / "red_flag_codes.csv"
    if not rf_path.exists():
        return None
    rdf = pd.read_csv(rf_path)
    for col in ("code", "red_flag_code", "red_flag", rdf.columns[0]):
        if col in rdf.columns:
            codes = sorted({str(x).strip() for x in rdf[col].dropna() if str(x).strip()})
            return codes or None
    return None


def _extract_targets(df: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    if "triage_level" not in df.columns:
        raise ValueError("Missing 'triage_level' column after merging intake_train.csv and train_labels.csv")

    raw_lvl = df["triage_level"].fillna("").astype(str).str.strip().str.upper()
    raw_lvl = raw_lvl.str.replace(r"^L([1-5])$", r"\1", regex=True)
    raw_lvl = raw_lvl.str.replace(r"^([1-5])\.0$", r"\1", regex=True)

    unassess = raw_lvl.isin(["ABSTAIN", "UNASSESSABLE", "CANNOT_ASSESS", ""]).to_numpy(dtype=int)

    for col in ("unassessable", "is_unassessable"):
        if col in df.columns:
            u = df[col].fillna(0).astype(str).str.strip().str.upper().isin(["1", "Y", "YES", "TRUE"]).to_numpy(dtype=int)
            unassess = np.maximum(unassess, u)
    for col in ("assessable", "is_assessable"):
        if col in df.columns:
            a = df[col].fillna(1).astype(str).str.strip().str.upper().isin(["0", "N", "NO", "FALSE"]).to_numpy(dtype=int)
            unassess = np.maximum(unassess, a)

    return raw_lvl, unassess


def _tune_rf_thresholds(X, Y_rf: np.ndarray, default: float = RED_FLAG_THRESHOLD) -> np.ndarray:
    thresholds = np.full(Y_rf.shape[1], default, dtype=float)
    grid = np.linspace(0.10, 0.75, 27)
    for j in range(Y_rf.shape[1]):
        y_col = Y_rf[:, j]
        pos = int(y_col.sum())
        neg = len(y_col) - pos
        cv = min(5, pos, neg)
        if cv < 2:
            continue
        oof = cross_val_predict(
            LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced"),
            X,
            y_col,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        best_t, best_f1 = default, -1.0
        for t in grid:
            score = f1_score(y_col, (oof >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1, best_t = score, float(t)
        thresholds[j] = best_t
    return thresholds


def _report_cv(X, y_lvl: np.ndarray, text_dim: int, max_folds: int = 3) -> dict:
    _, counts = np.unique(y_lvl, return_counts=True)
    if len(counts) < 2 or int(counts.min()) < 2:
        return {}
    n_splits = max(2, min(max_folds, int(counts.min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    classes = np.array(["1", "2", "3", "4", "5"])

    p_base = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), X, y_lvl, cv=skf, method="predict_proba")
    base_cls = np.unique(y_lvl)
    p_base_5 = align_5_probs(p_base, base_cls)
    y_base_pred = classes[np.argmax(p_base_5, axis=1)]

    p_stk_5 = np.zeros_like(p_base_5)
    for tr_idx, va_idx in skf.split(X, y_lvl):
        m = StackedClinicalEnsemble(text_dim=text_dim, random_state=42)
        m.fit(X[tr_idx], y_lvl[tr_idx])
        p_stk_5[va_idx] = align_5_probs(m.predict_proba(X[va_idx]), m.classes_)
    y_stk_pred = classes[np.argmax(p_stk_5, axis=1)]

    y_emg = np.isin(y_lvl, ["1", "2"]).astype(int)
    base_act_rw, _ = choose_optimal_action(p_base_5, np.zeros(len(y_lvl)), mode="real_world")
    stk_act_rw, _ = choose_optimal_action(p_stk_5, np.zeros(len(y_lvl)), mode="real_world")
    base_emg_rw = np.isin(base_act_rw, ["1", "2"]).astype(int)
    stk_emg_rw = np.isin(stk_act_rw, ["1", "2"]).astype(int)

    summary = {
        "n_folds": n_splits,
        "baseline_acc": float(accuracy_score(y_lvl, y_base_pred)),
        "baseline_macro_f1": float(f1_score(y_lvl, y_base_pred, average="macro", zero_division=0)),
        "baseline_logloss": float(log_loss(y_lvl, np.clip(p_base_5, 1e-6, 1.0), labels=classes)),
        "baseline_emg_recall_rw": float(recall_score(y_emg, base_emg_rw, zero_division=0)),
        "baseline_overtriage_rw": float(((base_emg_rw == 1) & (y_emg == 0)).sum() / max(1, (y_emg == 0).sum())),
        "stacked_acc": float(accuracy_score(y_lvl, y_stk_pred)),
        "stacked_macro_f1": float(f1_score(y_lvl, y_stk_pred, average="macro", zero_division=0)),
        "stacked_logloss": float(log_loss(y_lvl, np.clip(p_stk_5, 1e-6, 1.0), labels=classes)),
        "stacked_emg_recall_rw": float(recall_score(y_emg, stk_emg_rw, zero_division=0)),
        "stacked_overtriage_rw": float(((stk_emg_rw == 1) & (y_emg == 0)).sum() / max(1, (y_emg == 0).sum())),
    }

    print(f"\n=== {n_splits}-Fold Cross-Validation Comparison (Triage Head) ===")
    print(f"Baseline LR | Acc: {summary['baseline_acc']:.4f} | Macro-F1: {summary['baseline_macro_f1']:.4f} | LogLoss: {summary['baseline_logloss']:.4f} | L1/2 Recall (RW): {summary['baseline_emg_recall_rw']:.3f} | Over-triage: {summary['baseline_overtriage_rw']:.3f}")
    print(f"Stacked Ens | Acc: {summary['stacked_acc']:.4f} | Macro-F1: {summary['stacked_macro_f1']:.4f} | LogLoss: {summary['stacked_logloss']:.4f} | L1/2 Recall (RW): {summary['stacked_emg_recall_rw']:.3f} | Over-triage: {summary['stacked_overtriage_rw']:.3f}\n")
    return summary


def train_pipeline(data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR, cv_folds: int = 3) -> Path:
    intake = pd.read_csv(data_dir / "intake_train.csv")
    labels = pd.read_csv(data_dir / "train_labels.csv")
    df = intake.merge(labels, on="visit_id", how="inner")
    print(f"Loaded {len(df)} merged training rows from {data_dir}")

    cleaned = clean_vitals(df)
    raw_lvl, y_unassess = _extract_targets(df)

    extractor = ClinicalFeatureExtractor()
    X_all = extractor.fit_transform(cleaned)
    print(f"Feature matrix shape: {X_all.shape} (text_dim={extractor.text_dim_})")

    valid_lvl_mask = (y_unassess == 0) & raw_lvl.isin(["1", "2", "3", "4", "5"]).to_numpy()
    X_lvl = X_all[valid_lvl_mask]
    y_lvl = raw_lvl.to_numpy()[valid_lvl_mask]

    cv_summary = _report_cv(X_lvl, y_lvl, extractor.text_dim_, max_folds=cv_folds) if cv_folds >= 2 else {}

    triage_clf = StackedClinicalEnsemble(text_dim=extractor.text_dim_, C_lr=1.8, C_svc=0.5, random_state=42)
    triage_clf.fit(X_lvl, y_lvl)
    print(f"Triage ensemble weights (HGB, LR, SVC): {tuple(round(w, 2) for w in triage_clf.weights_)}")

    assess_clf = StackedClinicalEnsemble(text_dim=extractor.text_dim_, C_lr=1.5, C_svc=0.5, random_state=42)
    assess_clf.fit(X_all, y_unassess)

    dept_series = df["department"].fillna("General Medicine").astype(str).str.strip() if "department" in df.columns else pd.Series("General Medicine", index=df.index)
    dept_valid = dept_series.ne("").to_numpy()
    dept_clf = StackedClinicalEnsemble(text_dim=extractor.text_dim_, C_lr=2.5, C_svc=0.7, random_state=42)
    dept_clf.fit(X_all[dept_valid], dept_series.to_numpy()[dept_valid])

    rf_lists = df["red_flags"].map(_split_codes).tolist() if "red_flags" in df.columns else [[] for _ in range(len(df))]
    known_codes = _load_known_rf_codes(data_dir)
    rf_mlb = MultiLabelBinarizer(classes=known_codes) if known_codes else MultiLabelBinarizer()
    Y_rf = rf_mlb.fit_transform(rf_lists)

    if Y_rf.shape[1] > 0:
        rf_clf = OneVsRestClassifier(LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced"))
        rf_clf.fit(X_all, Y_rf)
        rf_thresholds = _tune_rf_thresholds(X_all, Y_rf, default=RED_FLAG_THRESHOLD)
    else:
        rf_clf = None
        rf_thresholds = np.array([], dtype=float)

    model_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = model_dir / "triage_bundle.joblib"
    joblib.dump(
        {
            "feature_extractor": extractor,
            "triage_clf": triage_clf,
            "assess_clf": assess_clf,
            "dept_clf": dept_clf,
            "rf_clf": rf_clf,
            "rf_mlb": rf_mlb,
            "rf_thresholds": rf_thresholds,
            "triage_classes": [str(c) for c in triage_clf.classes_],
            "model_version": "2.0-stacked-realworld",
            "cv_summary": cv_summary,
        },
        bundle_path,
    )
    print(f"Saved upgraded bundle to {bundle_path}")
    if len(rf_thresholds) > 0:
        print(f"Red-flag classes: {len(rf_mlb.classes_)} | Threshold range: [{rf_thresholds.min():.2f}, {rf_thresholds.max():.2f}]")
    return bundle_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train upgraded OPD triage ensemble.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--cv-folds", type=int, default=3, help="Set 0 to skip baseline vs stacked CV report")
    args = parser.parse_args()
    train_pipeline(data_dir=args.data_dir, model_dir=args.model_dir, cv_folds=args.cv_folds)
