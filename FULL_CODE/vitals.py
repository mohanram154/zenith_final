"""
Clinical vital-sign sanitization, derived physiological scores (NEWS2 partial, qSOFA,
Shock Index, Modified Shock Index, MAP), and comorbidity/medication risk extraction.
Safe for both legacy synthetic CSVs and real-world bedside intakes with missing fields.
"""
import re
import numpy as np
import pandas as pd

from config import VITAL_BOUNDS

CORE_VITAL_COLS = ["bp_systolic", "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct"]
EXTENDED_VITAL_COLS = CORE_VITAL_COLS + ["resp_rate", "blood_glucose_mgdl", "pain_score"]

HIGH_RISK_COND_RE = re.compile(
    r"\b(diabetes|dm|t2dm|sugar|hypertension|htn|high bp|cad|ihd|heart|cardiac|mi|cabg|stent|"
    r"ckd|kidney|renal|dialysis|copd|asthma|tb|tuberculosis|cancer|malignan|chemo|hiv|"
    r"immunocomp|transplant|stroke|cva|epilep|seizure|cirrhosis|liver|pregnant|pregnancy)\b",
    re.I,
)
ANTICOAG_RE = re.compile(
    r"\b(warfarin|acitrom|apixaban|rivaroxaban|dabigatran|heparin|enoxaparin|"
    r"clopidogrel|ecosprin|aspirin|ticagrelor|blood thinner)\b",
    re.I,
)
HYPO_RISK_MED_RE = re.compile(
    r"\b(insulin|glimepiride|gliclazide|glipizide|glibenclamide|sulfonylurea)\b",
    re.I,
)
IMMUNOSUPP_RE = re.compile(
    r"\b(prednisolone|dexamethasone|steroid|methotrexate|tacrolimus|cyclosporine|azathioprine)\b",
    re.I,
)


def _norm_avpu(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "UNKNOWN"
    s = str(val).strip().upper()
    if not s or s in ("NAN", "NONE", "N/A", "UNKNOWN"):
        return "UNKNOWN"
    if s in ("A", "C", "V", "P", "U"):
        return s
    if "UNRESP" in s or "UNCON" in s or "COMA" in s:
        return "U"
    if "PAIN" in s:
        return "P"
    if "VOICE" in s or "DROWSY" in s:
        return "V"
    if "CONFUS" in s or "AGIT" in s or "DELIR" in s:
        return "C"
    if "ALERT" in s:
        return "A"
    return "UNKNOWN"


def compute_age_years_months(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    age_y = (
        pd.to_numeric(df["age_years"], errors="coerce")
        if "age_years" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    age_m = (
        pd.to_numeric(df["age_months"], errors="coerce")
        if "age_months" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )

    total_months = pd.Series(np.nan, index=df.index, dtype=float)
    only_m = age_y.isna() & age_m.notna()
    zero_y = age_y.eq(0) & age_m.notna()
    infant_combo = age_y.notna() & age_y.gt(0) & age_y.lt(2) & age_m.notna()
    normal_y = age_y.notna() & ~(zero_y | infant_combo)

    total_months.loc[only_m] = age_m.loc[only_m]
    total_months.loc[zero_y] = age_m.loc[zero_y]
    total_months.loc[infant_combo] = np.where(
        age_m.loc[infant_combo] >= 12.0,
        age_m.loc[infant_combo],
        age_y.loc[infant_combo] * 12.0 + age_m.loc[infant_combo],
    )
    total_months.loc[normal_y] = age_y.loc[normal_y] * 12.0
    total_months.loc[age_y.isna() & age_m.isna()] = np.nan

    return total_months / 12.0, total_months


def compute_news2_partial(out: pd.DataFrame) -> pd.Series:
    """Adult RCP NEWS2 partial score across available vitals (omits supplemental O2 flag)."""
    score = pd.Series(0.0, index=out.index)
    any_obs = pd.Series(False, index=out.index)

    rr = out["resp_rate"]
    m = rr.notna()
    any_obs |= m
    score += np.where(m & ((rr <= 8) | (rr >= 25)), 3, 0)
    score += np.where(m & (rr >= 21) & (rr <= 24), 2, 0)
    score += np.where(m & (rr >= 9) & (rr <= 11), 1, 0)

    spo2 = out["spo2_pct"]
    m = spo2.notna()
    any_obs |= m
    score += np.where(m & (spo2 <= 91), 3, 0)
    score += np.where(m & (spo2 >= 92) & (spo2 <= 93), 2, 0)
    score += np.where(m & (spo2 >= 94) & (spo2 <= 95), 1, 0)

    sbp = out["bp_systolic"]
    m = sbp.notna()
    any_obs |= m
    score += np.where(m & ((sbp <= 90) | (sbp >= 220)), 3, 0)
    score += np.where(m & (sbp >= 91) & (sbp <= 100), 2, 0)
    score += np.where(m & (sbp >= 101) & (sbp <= 110), 1, 0)

    hr = out["pulse_bpm"]
    m = hr.notna()
    any_obs |= m
    score += np.where(m & ((hr <= 40) | (hr >= 131)), 3, 0)
    score += np.where(m & (hr >= 111) & (hr <= 130), 2, 0)
    score += np.where(m & (((hr >= 41) & (hr <= 50)) | ((hr >= 91) & (hr <= 110))), 1, 0)

    temp = out["temp_c"]
    m = temp.notna()
    any_obs |= m
    score += np.where(m & (temp <= 35.0), 3, 0)
    score += np.where(m & (temp >= 39.1), 2, 0)
    score += np.where(m & (((temp >= 35.1) & (temp <= 36.0)) | ((temp >= 38.1) & (temp <= 39.0))), 1, 0)

    avpu = out["avpu_norm"]
    m = avpu != "UNKNOWN"
    any_obs |= m
    score += np.where(m & (avpu != "A"), 3, 0)

    return score.where(any_obs, np.nan)


def compute_qsofa(out: pd.DataFrame) -> pd.Series:
    """Quick SOFA (0-3) sepsis screening score: RR >= 22, SBP <= 100, altered mental status."""
    s = pd.Series(0.0, index=out.index)
    obs = pd.Series(False, index=out.index)

    m = out["resp_rate"].notna()
    obs |= m
    s += np.where(m & (out["resp_rate"] >= 22), 1.0, 0.0)

    m = out["bp_systolic"].notna()
    obs |= m
    s += np.where(m & (out["bp_systolic"] <= 100), 1.0, 0.0)

    m = out["avpu_norm"] != "UNKNOWN"
    obs |= m
    s += np.where(m & (out["avpu_norm"] != "A"), 1.0, 0.0)

    return s.where(obs, np.nan)


def clean_vitals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in EXTENDED_VITAL_COLS:
        if col not in out.columns:
            out[col] = np.nan
        s = pd.to_numeric(out[col], errors="coerce")
        if col != "pain_score":
            s = s.where(s > 0, np.nan)
        out[col] = s

    # Convert °F mistakenly entered in °C field (86-113°F) BEFORE applying °C bounds
    f_mask = out["temp_c"].between(86.0, 113.0, inclusive="both")
    out.loc[f_mask, "temp_c"] = (out.loc[f_mask, "temp_c"] - 32.0) * (5.0 / 9.0)

    # Apply wide physiological bounds so genuine critical vitals stay intact
    for col, (lo, hi) in VITAL_BOUNDS.items():
        if col in out.columns:
            out[col] = out[col].where(out[col].between(lo, hi, inclusive="both"), np.nan)

    # Swap inverted SBP/DBP when both readings are valid
    swap_mask = (
        out["bp_systolic"].notna()
        & out["bp_diastolic"].notna()
        & (out["bp_diastolic"] > out["bp_systolic"])
    )
    if swap_mask.any():
        old_sbp = out.loc[swap_mask, "bp_systolic"].copy()
        out.loc[swap_mask, "bp_systolic"] = out.loc[swap_mask, "bp_diastolic"]
        out.loc[swap_mask, "bp_diastolic"] = old_sbp

    # Demographics & mental status normalization
    total_years, total_months = compute_age_years_months(out)
    out["age_years_clean"] = total_years
    out["age_months_clean"] = total_months
    out["is_infant_lt3m"] = (total_months < 3.0).astype(float).where(total_months.notna(), 0.0)
    out["is_pediatric"] = (total_years < 10.0).astype(float).where(total_years.notna(), 0.0)
    out["is_elderly"] = (total_years >= 60.0).astype(float).where(total_years.notna(), 0.0)

    preg_col = out["pregnant"] if "pregnant" in out.columns else pd.Series("", index=out.index)
    out["is_pregnant"] = (
        preg_col.fillna("").astype(str).str.strip().str.upper().isin(["Y", "YES", "TRUE", "1"]).astype(float)
    )

    arr_col = out["arrival_mode"] if "arrival_mode" in out.columns else pd.Series("", index=out.index)
    out["is_ambulance"] = (
        arr_col.fillna("").astype(str).str.lower().str.contains("ambul", na=False).astype(float)
    )

    avpu_col = out["avpu"] if "avpu" in out.columns else pd.Series("UNKNOWN", index=out.index)
    out["avpu_norm"] = avpu_col.map(_norm_avpu)

    # Hemodynamic & clinical acuity features
    sbp, dbp, hr = out["bp_systolic"], out["bp_diastolic"], out["pulse_bpm"]
    out["pulse_pressure"] = sbp - dbp
    out["map_mmhg"] = (sbp + 2.0 * dbp) / 3.0
    out["shock_index"] = np.where(hr.notna() & sbp.notna() & (sbp > 0), hr / sbp, np.nan)
    out["modified_shock_index"] = np.where(
        hr.notna() & out["map_mmhg"].notna() & (out["map_mmhg"] > 0),
        hr / out["map_mmhg"],
        np.nan,
    )
    out["news2_partial_score"] = compute_news2_partial(out)
    out["qsofa_score"] = compute_qsofa(out)

    # Data completeness cues (critical for separating ABSTAIN vs genuine emergency)
    out["valid_vitals_count"] = out[CORE_VITAL_COLS].notna().sum(axis=1).astype(float)
    out["missing_vitals_count"] = (len(CORE_VITAL_COLS) - out["valid_vitals_count"]).astype(float)
    out["has_any_vital"] = (out["valid_vitals_count"] > 0).astype(float)

    cc = (
        out["chief_complaint"].fillna("").astype(str).str.strip()
        if "chief_complaint" in out.columns
        else pd.Series("", index=out.index)
    )
    kc = (
        out["known_conditions"].fillna("").astype(str).str.strip()
        if "known_conditions" in out.columns
        else pd.Series("", index=out.index)
    )
    med = (
        out["current_medications"].fillna("").astype(str).str.strip()
        if "current_medications" in out.columns
        else pd.Series("", index=out.index)
    )

    out["complaint_char_len"] = cc.str.len().astype(float)
    out["complaint_word_count"] = cc.str.split().str.len().astype(float)
    out["comorbidity_risk_count"] = kc.map(lambda s: float(len(set(HIGH_RISK_COND_RE.findall(s)))))
    out["on_anticoagulant"] = med.map(lambda s: float(bool(ANTICOAG_RE.search(s))))
    out["on_hypo_risk_med"] = med.map(lambda s: float(bool(HYPO_RISK_MED_RE.search(s))))
    out["on_immunosupp"] = med.map(lambda s: float(bool(IMMUNOSUPP_RE.search(s))))

    return out
