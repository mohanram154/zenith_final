"""
Multi-layer real-world clinical safety override engine:
  Layer 0: Zero-vital visual / crash-sign / life-threat text bypass (negation-safe)
  Layer 1: Age-adjusted critical vitals (SpO2, RR, PALS/Adult/Pregnancy BP, HR, Temp, GRBS)
  Layer 2: Composite deterioration alerts (Shock Index, NEWS2 partial, qSOFA, anticoagulant bleed)
"""
import re
from typing import Optional
import pandas as pd

from config import CRITICAL_VITALS as CV

NEG_BEFORE_RE = re.compile(r"\b(no|not|without|denies|never|nil|ruled out|negative for)\b")
NEG_AFTER_RE = re.compile(r"^\s*(nahi|nhi|nahin|illai|illa|ledu|kadu)\b")

ZERO_VITAL_L1_PATTERNS = [
    ("Unresponsive / Unconscious", r"\b(unconscious|unresponsive|not responding|behosh|spruha ledu|mayakkam|coma)\b"),
    ("Apnoea / Gasping / Not Breathing", r"\b(not breathing|no breathing|apnea|apnoea|gasping|saans nahi aa rahi|moochu illai|oopiri aadadam ledu)\b"),
    ("Cardiac Arrest / No Pulse", r"\b(cardiac arrest|no pulse|pulseless|heart stopped)\b"),
    ("Choking / Airway Obstruction", r"\b(choking|airway blocked|airway obstruction|stridor|gala band)\b"),
    ("Active / Continuous Seizure", r"\b(active seizure|continuous seizure|status epilepticus|fitting now)\b"),
    ("Massive / Uncontrolled Bleeding", r"\b(massive bleeding|heavy bleeding|profuse bleeding|uncontrolled bleeding|arterial bleed|raktha sravam)\b"),
    ("Anaphylaxis / Airway Swelling", r"\b(anaphylaxis|tongue swelling|throat swelling|severe allergic reaction)\b"),
    ("Major Obstetric Hemorrhage / Eclampsia", r"\b(eclampsia|postpartum hemorrhage|pph|heavy vaginal bleeding|severe pv bleed)\b"),
]

URGENT_L2_TEXT_PATTERNS = [
    ("Suspected Acute Stroke (FAST)", r"\b(face droop|slurred speech|one side weak|hemiparesis|hemiplegia|acute stroke|lakwa|pakshavatham)\b"),
    ("High-Risk Cardiac Chest Pain", r"\b(crushing chest pain|chest pain.{0,25}(sweat|pasina|arm|jaw|breath)|chhati mein.{0,20}dard.{0,20}(pasina|ghabrahat)|gunde noppi)\b"),
    ("Poisoning / Overdose / Envenomation", r"\b(snake bite|envenomation|poisoning|consumed poison|overdose|organophosphate)\b"),
]


def _f(val) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _is_negated(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 28) : start]
    after = text[end : min(len(text), end + 18)]
    return bool(NEG_BEFORE_RE.search(before)) or bool(NEG_AFTER_RE.search(after))


def _age_years_months(row: pd.Series) -> tuple[Optional[float], Optional[float]]:
    y = _f(row.get("age_years_clean"))
    m = _f(row.get("age_months_clean"))
    if y is not None or m is not None:
        return y, m
    age_y = _f(row.get("age_years"))
    age_m = _f(row.get("age_months"))
    if age_y is None and age_m is None:
        return None, None
    if age_y is None or age_y == 0:
        tm = age_m if age_m is not None else 0.0
    elif age_m is not None and age_y < 2:
        tm = age_m if age_m >= 12 else age_y * 12.0 + age_m
    else:
        tm = age_y * 12.0
    return tm / 12.0, tm


def check_hard_escalation(
    row: pd.Series,
    allowed_rfs: Optional[set[str]] = None,
) -> tuple[Optional[int], list[str], list[str]]:
    """
    Evaluate real-world clinical escalation rules safely even when vitals are missing.
    Returns (forced_level [1..5 or None], audit_reasons, forced_red_flag_codes).
    """
    forced_level: Optional[int] = None
    reasons: list[str] = []
    forced_rfs: list[str] = []

    def esc(level: int, msg: str, rf_code: Optional[str] = None) -> None:
        nonlocal forced_level
        forced_level = level if forced_level is None else min(forced_level, level)
        reasons.append(msg)
        if rf_code and rf_code not in forced_rfs:
            if allowed_rfs is None or rf_code in allowed_rfs:
                forced_rfs.append(rf_code)

    text = " ".join(str(row.get(c, "") or "") for c in ("chief_complaint", "known_conditions")).lower()
    med_text = str(row.get("current_medications", "") or "").lower()

    # Layer 0: Zero-Vital immediate life-threat text cues (negation-safe)
    for label, pat in ZERO_VITAL_L1_PATTERNS:
        for match in re.finditer(pat, text):
            if not _is_negated(text, match.start(), match.end()):
                esc(1, f"Zero-Vital Immediate Life-Threat Cue: {label}")
                break

    for label, pat in URGENT_L2_TEXT_PATTERNS:
        for match in re.finditer(pat, text):
            if not _is_negated(text, match.start(), match.end()):
                esc(2, f"High-Acuity Clinical Cue: {label}")
                break

    # Mental status (AVPU)
    avpu = str(row.get("avpu_norm") or row.get("avpu") or "UNKNOWN").strip().upper()
    if avpu in ("P", "U") or avpu.startswith("UNRESP") or avpu.startswith("PAIN"):
        esc(1, f"Critical Mental Status (AVPU = {avpu}) — Immediate airway/resuscitation check")
    elif avpu in ("C", "V") or avpu.startswith("CONFUS") or avpu.startswith("VOICE"):
        esc(2, f"Altered Mental Status (AVPU = {avpu}) — Urgent clinician evaluation")

    years, months = _age_years_months(row)
    is_ped = years is not None and years < 10.0
    pregnant = str(row.get("pregnant", "")).strip().upper() in ("Y", "YES", "TRUE", "1")

    sbp = _f(row.get("bp_systolic"))
    dbp = _f(row.get("bp_diastolic"))
    hr = _f(row.get("pulse_bpm"))
    temp = _f(row.get("temp_c"))
    spo2 = _f(row.get("spo2_pct"))
    rr = _f(row.get("resp_rate"))
    grbs = _f(row.get("blood_glucose_mgdl"))
    pain = _f(row.get("pain_score"))
    shock_idx = _f(row.get("shock_index"))
    news2 = _f(row.get("news2_partial_score"))
    qsofa = _f(row.get("qsofa_score"))

    # Layer 1: Individual critical vitals
    if spo2 is not None:
        if spo2 < CV["spo2_l1"]:
            esc(1, f"Critical Hypoxia: SpO2 {spo2:.0f}% < {CV['spo2_l1']:.0f}%")
        elif spo2 < CV["spo2_l2"]:
            esc(2, f"Low Oxygen Saturation: SpO2 {spo2:.0f}% < {CV['spo2_l2']:.0f}%")

    if rr is not None:
        if rr <= CV["rr_crit_low_l1"] or rr >= CV["rr_crit_high_l1"]:
            esc(1, f"Critical Respiratory Rate: {rr:.0f}/min")
        elif not is_ped and rr >= CV["rr_high_l2"]:
            esc(2, f"Severe Tachypnoea: RR {rr:.0f}/min >= {CV['rr_high_l2']:.0f}")

    if is_ped:
        if months is not None and months < 1.0:
            pals_min, hr_hi, hr_lo = 60.0, 180.0, 100.0
        elif years < 1.0:
            pals_min, hr_hi, hr_lo = 70.0, 170.0, 90.0
        elif years < 5.0:
            pals_min, hr_hi, hr_lo = 70.0 + 2.0 * int(years), 150.0, 75.0
        else:
            pals_min, hr_hi, hr_lo = 70.0 + 2.0 * int(years), 135.0, 60.0
        if sbp is not None and sbp < pals_min:
            esc(1, f"Paediatric PALS Hypotension: SBP {sbp:.0f} < {pals_min:.0f} mmHg")
        if hr is not None and (hr >= hr_hi or hr <= hr_lo):
            esc(2, f"Paediatric Abnormal Heart Rate: {hr:.0f} bpm")
    else:
        if sbp is not None:
            if sbp < CV["adult_sbp_l1"]:
                esc(1, f"Adult Shock: SBP {sbp:.0f} < {CV['adult_sbp_l1']:.0f} mmHg")
            elif sbp <= CV["adult_sbp_low_l2"]:
                esc(2, f"Hypotension: SBP {sbp:.0f} <= {CV['adult_sbp_low_l2']:.0f} mmHg")
            elif sbp >= CV["adult_sbp_high_l2"]:
                esc(2, f"Hypertensive Crisis: SBP {sbp:.0f} >= {CV['adult_sbp_high_l2']:.0f} mmHg")
        if dbp is not None and dbp >= CV["adult_dbp_high_l2"]:
            esc(2, f"Severe Diastolic Hypertension: DBP {dbp:.0f} >= {CV['adult_dbp_high_l2']:.0f} mmHg")
        if hr is not None:
            if hr >= CV["adult_hr_high_l1"] or hr <= CV["adult_hr_low_l1"]:
                esc(1, f"Life-Threatening Heart Rate: {hr:.0f} bpm")
            elif hr >= CV["adult_hr_high_l2"] or hr <= CV["adult_hr_low_l2"]:
                esc(2, f"Extreme Heart Rate: {hr:.0f} bpm")

    if pregnant and (
        (sbp is not None and sbp >= CV["preg_sbp_l2"])
        or (dbp is not None and dbp >= CV["preg_dbp_l2"])
    ):
        esc(2, f"Severe Pregnancy Hypertension: BP {sbp or 'N/A'}/{dbp or 'N/A'} mmHg")

    if temp is not None:
        if months is not None and months < 3.0:
            if temp >= CV["infant_temp_high_l2"]:
                esc(2, f"Febrile Infant (<3m): Temp {temp:.1f}°C >= {CV['infant_temp_high_l2']:.1f}°C", "RF_HIGH_FEVER_INFANT")
            elif temp < CV["infant_temp_low_l2"]:
                esc(2, f"Infant Hypothermia (<3m): Temp {temp:.1f}°C < {CV['infant_temp_low_l2']:.1f}°C")
        else:
            if temp < CV["temp_hypothermia_l1"]:
                esc(1, f"Severe Hypothermia: Temp {temp:.1f}°C < {CV['temp_hypothermia_l1']:.1f}°C")
            elif temp >= CV["temp_extreme_high_l2"] or temp < CV["temp_extreme_low_l2"]:
                esc(2, f"Extreme Temperature: {temp:.1f}°C")

    if grbs is not None:
        if grbs < CV["grbs_crit_low_l1"]:
            esc(1, f"Severe Hypoglycemia: GRBS {grbs:.0f} mg/dL < {CV['grbs_crit_low_l1']:.0f}")
        elif grbs < CV["grbs_low_l2"]:
            esc(2, f"Hypoglycemia: GRBS {grbs:.0f} mg/dL < {CV['grbs_low_l2']:.0f}")
        elif grbs >= CV["grbs_high_l2"]:
            esc(2, f"Severe Hyperglycemia (DKA/HHS risk): GRBS {grbs:.0f} mg/dL >= {CV['grbs_high_l2']:.0f}")

    if pain is not None and pain >= CV["severe_pain_l2"]:
        esc(2, f"Severe Distress Pain Score: {pain:.0f}/10")

    # Layer 2: Composite deterioration & medication-risk combinations
    if not is_ped:
        if shock_idx is not None:
            if shock_idx >= CV["shock_index_l1"]:
                esc(1, f"Critical Shock Index: {shock_idx:.2f} >= {CV['shock_index_l1']:.2f}")
            elif shock_idx >= CV["shock_index_l2"]:
                esc(2, f"Elevated Shock Index: {shock_idx:.2f} >= {CV['shock_index_l2']:.2f}")
        if news2 is not None and news2 >= CV["news2_high_l2"]:
            esc(2, f"High Aggregate NEWS2 Score (partial): {news2:.0f} >= {CV['news2_high_l2']:.0f}")
        if qsofa is not None and qsofa >= CV["qsofa_high_l2"]:
            esc(2, f"Positive qSOFA Sepsis Screen: {qsofa:.0f}/3")

    if re.search(r"\b(warfarin|acitrom|apixaban|rivaroxaban|dabigatran|clopidogrel|heparin)\b", med_text):
        if re.search(r"\b(head injury|fall|sar mein chot|bleed|khoon|black stool|melena)\b", text):
            esc(2, "Anticoagulated Patient with Bleeding / Head-Injury Risk")

    return forced_level, reasons, forced_rfs
