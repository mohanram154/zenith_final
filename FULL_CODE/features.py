"""
Multilingual clinical text normalizer (English, Hinglish/Hindi, Telugu, Tamil, clerk shorthand),
negation tagging, and unified sparse+dense feature extractor with missingness indicators.
"""
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEXT_COLS = ["chief_complaint", "known_conditions", "current_medications"]

NUM_COLS = [
    "age_years_clean",
    "age_months_clean",
    "bp_systolic",
    "bp_diastolic",
    "pulse_bpm",
    "temp_c",
    "spo2_pct",
    "resp_rate",
    "blood_glucose_mgdl",
    "pain_score",
    "pulse_pressure",
    "map_mmhg",
    "shock_index",
    "modified_shock_index",
    "news2_partial_score",
    "qsofa_score",
    "valid_vitals_count",
    "missing_vitals_count",
    "has_any_vital",
    "complaint_char_len",
    "complaint_word_count",
    "comorbidity_risk_count",
    "on_anticoagulant",
    "on_hypo_risk_med",
    "on_immunosupp",
    "is_infant_lt3m",
    "is_pediatric",
    "is_elderly",
    "is_pregnant",
    "is_ambulance",
]

CAT_COLS = ["sex", "pregnant", "arrival_mode", "avpu_norm"]

CLINICAL_SYNONYMS: list[tuple[str, str]] = [
    (r"\b(chhati mein dard|seene mein dard|chati dard|gunde noppi|nenju vali|chest tightness|chest heaviness|chest pressure|chest pain|c/p)\b", " sym_chest_pain "),
    (r"\b(pasina|chamata|vervai|sweating|diaphoresis)\b", " sym_diaphoresis "),
    (r"\b(ghabrahat|palpitation|dil tez|dhadkan tez|gunde dadha|nenju padapadappu)\b", " sym_palpitation "),
    (r"\b(saans nahi aa rahi|saans ruk|moochu illai|oopiri aadadam ledu|not breathing|no breathing|apnea|apnoea|gasping)\b", " sym_apnea "),
    (r"\b(saans phool|saans lene mein takleef|dam ghut|oopiri|moochu thinaral|sob|dyspnea|dyspnoea|breathless|shortness of breath|difficulty breathing)\b", " sym_dyspnea "),
    (r"\b(khansi|daggu|irumal|cough)\b", " sym_cough "),
    (r"\b(choking|airway blocked|gala band)\b", " sym_choking "),
    (r"\b(behosh|spruha ledu|mayakkam|unconscious|unresponsive|not responding|collapsed|coma|syncope|fainting|fainted)\b", " sym_unconscious "),
    (r"\b(daura|mirgi|fits|murcha|valippu|seizure|convulsion)\b", " sym_seizure "),
    (r"\b(face droop|slurred speech|bolt nahi|maata raavatledu|one side weak|paralysis|stroke|cva|lakwa|pakshavatham)\b", " sym_stroke "),
    (r"\b(chakkar|thala thirugudu|dizziness|vertigo|giddiness|confused|confusion|delirium|drowsy|altered sensorium)\b", " sym_altered_neuro "),
    (r"\b(khoon beh raha|khoon aa raha|raktha sravam|rattham|heavy bleeding|massive bleeding|profuse bleeding|hemorrhage|haemorrhage|blood vomiting|hematemesis|melena|bleeding)\b", " sym_bleeding "),
    (r"\b(road accident|rta|head injury|sar mein chot|tala debbha|thalai adi|burn|burns|fall from height|fracture|snake bite|saamp|paambu|pamu|poison|zahar|visham|overdose)\b", " sym_trauma_tox "),
    (r"\b(tez bukhar|high fever|bukhar|jwaram|kaichal|febrile|fever)\b", " sym_fever "),
    (r"\b(ulti|vaanthulu|vaanthi|vomit|vomiting)\b", " sym_vomiting "),
    (r"\b(dast|loose motion|diarrhea|diarrhoea|bedhi|vethala)\b", " sym_diarrhea "),
    (r"\b(pet dard|kadupu noppi|vayiru vali|abdomen pain|abdominal pain|stomach pain|epigastric)\b", " sym_abd_pain "),
    (r"\b(sir dard|tala noppi|thalai vali|headache)\b", " sym_headache "),
    (r"\b(badan dard|body ache|myalgia|joint pain|gathiya)\b", " sym_body_pain "),
    (r"\b(tongue swelling|lip swelling|throat swelling|facial swelling|hives|anaphylaxis|severe allergy)\b", " sym_anaphylaxis "),
    (r"\b(labour pain|labor pain|water broke|pv bleed|vaginal bleeding|bleeding in pregnancy|eclampsia)\b", " sym_obstetric_emg "),
    (r"\b(doctor ko dikhana|checkup|follow up|routine|refill|report dikhana|dawai chahiye|certificate)\b", " sym_routine_vague "),
]

NEG_PREFIX_RE = re.compile(r"\b(no|not|without|denies|never|negative for|nil)\s+(sym_[a-z_]+)\b")
NEG_SUFFIX_RE = re.compile(r"\b(sym_[a-z_]+)\s+(nahi|nhi|nahin|illai|illa|ledu|kadu)\b")


def normalize_clinical_text(text: str) -> str:
    s = str(text or "").lower()
    s = re.sub(r"[/|;]+", " , ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""

    for pat, repl in CLINICAL_SYNONYMS:
        if re.search(pat, s):
            s = re.sub(pat, repl, s)
    s = re.sub(r"\s+", " ", s).strip()

    s = NEG_PREFIX_RE.sub(lambda m: f"neg_{m.group(2)}", s)
    s = NEG_SUFFIX_RE.sub(lambda m: f"neg_{m.group(1)}", s)

    canonical_hits = re.findall(r"(?<!neg_)\bsym_[a-z_]+\b", s)
    if canonical_hits:
        return s + " " + " ".join(sorted(set(canonical_hits)))
    return s


class ClinicalFeatureExtractor:
    """Fuses word/char TF-IDF features with imputed+indicated numeric & OHE features."""

    def __init__(self, max_word_features: int = 16000, max_char_features: int = 18000):
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_word_features,
            sublinear_tf=True,
            min_df=2,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z0-9_]{2,}\b",
        )
        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_char_features,
            sublinear_tf=True,
            min_df=3,
        )
        self.num_pipe_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ])
        self.cat_ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.text_dim_ = 0

    def _build_corpus(self, df: pd.DataFrame) -> pd.Series:
        parts = [
            df[col].fillna("").astype(str) if col in df.columns else pd.Series("", index=df.index)
            for col in TEXT_COLS
        ]
        raw = parts[0] + " | " + parts[1] + " | " + parts[2]
        return raw.map(normalize_clinical_text)

    def _prep_num(self, df: pd.DataFrame) -> np.ndarray:
        out = pd.DataFrame(index=df.index)
        for c in NUM_COLS:
            out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
        return out.to_numpy(dtype=np.float32)

    def _prep_cat(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for c in CAT_COLS:
            if c in df.columns:
                out[c] = df[c].fillna("UNKNOWN").astype(str).str.strip().str.upper().replace("", "UNKNOWN")
            else:
                out[c] = "UNKNOWN"
        return out

    def fit_transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        corpus = self._build_corpus(df)
        if len(corpus) < 6:
            self.word_vec_.set_params(min_df=1)
            self.char_vec_.set_params(min_df=1)
        X_w = self.word_vec_.fit_transform(corpus)
        X_c = self.char_vec_.fit_transform(corpus)
        self.text_dim_ = X_w.shape[1] + X_c.shape[1]

        X_num = self.num_pipe_.fit_transform(self._prep_num(df))
        X_cat = self.cat_ohe_.fit_transform(self._prep_cat(df))
        return sp.hstack([X_w, X_c, sp.csr_matrix(X_num), X_cat], format="csr")

    def transform(self, df: pd.DataFrame) -> sp.csr_matrix:
        corpus = self._build_corpus(df)
        X_w = self.word_vec_.transform(corpus)
        X_c = self.char_vec_.transform(corpus)

        X_num = self.num_pipe_.transform(self._prep_num(df))
        X_cat = self.cat_ohe_.transform(self._prep_cat(df))
        return sp.hstack([X_w, X_c, sp.csr_matrix(X_num), X_cat], format="csr")
