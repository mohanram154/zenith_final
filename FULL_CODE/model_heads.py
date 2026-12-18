"""
Stacked sparse+dense ensembles compatible with joblib pickling and predict_proba(X) APIs.
Combines LogisticRegression + Calibrated LinearSVC (on TF-IDF) with HistGradientBoostingClassifier
(on OOF text probabilities + clinical vitals/scores), blended via OOF log-loss optimization.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC


class StackedClinicalEnsemble:
    """
    Leakage-free 2-stage stacker expecting matrix X = [X_tfidf (0:text_dim), X_dense (text_dim:)].
    Preserves un-warped base-rate posteriors for downstream Bayes-optimal cost optimization.
    """

    def __init__(self, text_dim: int, C_lr: float = 1.8, C_svc: float = 0.5, random_state: int = 42):
        self.text_dim = int(text_dim)
        self.C_lr = C_lr
        self.C_svc = C_svc
        self.random_state = random_state

        self.classes_: np.ndarray | None = None
        self.lr_: LogisticRegression | None = None
        self.svc_: CalibratedClassifierCV | None = None
        self.hgb_: HistGradientBoostingClassifier | None = None
        self.weights_: tuple[float, float, float] = (0.50, 0.30, 0.20)
        self.use_stack_: bool = True
        self.use_svc_: bool = True
        self._single_class_: bool = False

    def _split(self, X) -> tuple[sp.csr_matrix, np.ndarray]:
        X_csr = sp.csr_matrix(X)
        X_txt = X_csr[:, : self.text_dim]
        X_num = X_csr[:, self.text_dim :].toarray().astype(np.float32)
        return X_txt, X_num

    def _make_hgb(self, n_samples: int) -> HistGradientBoostingClassifier:
        min_leaf = max(2, min(20, n_samples // 40))
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=min_leaf,
            l2_regularization=1.5,
            early_stopping="auto",
            random_state=self.random_state,
        )

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_, counts = np.unique(y_arr, return_counts=True)
        n_samples = len(y_arr)
        min_c = int(counts.min())

        if len(self.classes_) == 1:
            self._single_class_ = True
            self.use_stack_ = False
            self.use_svc_ = False
            return self

        self._single_class_ = False
        X_txt, X_num = self._split(X)
        self.lr_ = LogisticRegression(C=self.C_lr, max_iter=1000)

        if min_c < 2 or X_txt.shape[1] == 0:
            self.use_stack_ = False
            self.use_svc_ = False
            self.lr_.fit(sp.csr_matrix(X), y_arr)
            return self

        n_splits = max(2, min(5, min_c))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        oof_lr = cross_val_predict(
            LogisticRegression(C=self.C_lr, max_iter=1000),
            X_txt,
            y_arr,
            cv=skf,
            method="predict_proba",
        )

        min_in_fold = min_c - int(np.ceil(min_c / n_splits))
        if min_in_fold >= 2:
            inner_cv = 2 if min_in_fold < 5 else 3
            self.use_svc_ = True
            self.svc_ = CalibratedClassifierCV(
                estimator=LinearSVC(C=self.C_svc, dual="auto", max_iter=3000),
                method="sigmoid",
                cv=inner_cv,
            )
            oof_svc = cross_val_predict(
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=self.C_svc, dual="auto", max_iter=3000),
                    method="sigmoid",
                    cv=inner_cv,
                ),
                X_txt,
                y_arr,
                cv=skf,
                method="predict_proba",
            )
            X_meta = np.hstack([oof_lr, oof_svc, X_num])
        else:
            self.use_svc_ = False
            oof_svc = oof_lr
            X_meta = np.hstack([oof_lr, X_num])

        oof_hgb = cross_val_predict(
            self._make_hgb(n_samples),
            X_meta,
            y_arr,
            cv=skf,
            method="predict_proba",
        )

        best_loss = float("inf")
        best_w = (0.50, 0.30, 0.20) if self.use_svc_ else (0.55, 0.45, 0.0)
        step_range = np.linspace(0.0, 1.0, 11)
        for w_hgb in step_range:
            if self.use_svc_:
                for w_lr in step_range:
                    w_svc = round(1.0 - w_hgb - w_lr, 4)
                    if w_svc < -1e-9:
                        continue
                    w_svc = max(0.0, w_svc)
                    blend = w_hgb * oof_hgb + w_lr * oof_lr + w_svc * oof_svc
                    blend = np.clip(blend, 1e-6, 1.0)
                    blend /= blend.sum(axis=1, keepdims=True)
                    loss = log_loss(y_arr, blend, labels=self.classes_)
                    if loss < best_loss:
                        best_loss = loss
                        best_w = (float(w_hgb), float(w_lr), float(w_svc))
            else:
                w_lr = 1.0 - w_hgb
                blend = w_hgb * oof_hgb + w_lr * oof_lr
                blend = np.clip(blend, 1e-6, 1.0)
                blend /= blend.sum(axis=1, keepdims=True)
                loss = log_loss(y_arr, blend, labels=self.classes_)
                if loss < best_loss:
                    best_loss = loss
                    best_w = (float(w_hgb), float(w_lr), 0.0)

        self.weights_ = best_w

        self.lr_.fit(X_txt, y_arr)
        if self.use_svc_:
            self.svc_.fit(X_txt, y_arr)
            X_meta_fit = np.hstack([oof_lr, oof_svc, X_num])
        else:
            X_meta_fit = np.hstack([oof_lr, X_num])

        self.hgb_ = self._make_hgb(n_samples)
        self.hgb_.fit(X_meta_fit, y_arr)
        self.use_stack_ = True
        return self

    def predict_proba(self, X) -> np.ndarray:
        n_rows = X.shape[0]
        if self._single_class_:
            return np.ones((n_rows, 1), dtype=float)
        if not self.use_stack_:
            probs = self.lr_.predict_proba(sp.csr_matrix(X))
            return np.clip(probs, 1e-6, 1.0)

        X_txt, X_num = self._split(X)
        p_lr = self.lr_.predict_proba(X_txt)
        if self.use_svc_:
            p_svc = self.svc_.predict_proba(X_txt)
            X_meta = np.hstack([p_lr, p_svc, X_num])
        else:
            p_svc = p_lr
            X_meta = np.hstack([p_lr, X_num])

        p_hgb = self.hgb_.predict_proba(X_meta)
        w_hgb, w_lr, w_svc = self.weights_
        probs = w_hgb * p_hgb + w_lr * p_lr + w_svc * p_svc
        probs = np.clip(probs, 1e-6, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
