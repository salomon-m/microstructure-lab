"""Model registry: linear, regularised, logistic and gradient-boosted trees.

All preprocessing statistics (scaling) are estimated on the training block only.
Hyper-parameters are selected on the chronological validation block, never on
the test block. Classification models (logit, hgb_cls) predict the sign of the
future return and expose a continuous score (log-odds / margin) used for IC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ["ols", "ridge", "lasso", "logit", "hgb_reg", "hgb_cls"]
CLASSIFICATION_MODELS = {"logit", "hgb_cls"}
LINEAR_MODELS = {"ols", "ridge", "lasso", "logit"}
TREE_MODELS = {"hgb_reg", "hgb_cls"}

MODEL_LABELS = {
    "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "logit": "Logistic",
    "hgb_reg": "Gradient-boosted trees (reg.)", "hgb_cls": "Gradient-boosted trees (clf.)",
}


@dataclass
class FittedModel:
    name: str
    task: str
    estimator: Any
    scaler: StandardScaler | None
    best_params: dict[str, Any] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)

    def predict(self, X) -> np.ndarray:
        Xs = self.scaler.transform(X) if self.scaler is not None else X
        if self.task == "classification":
            if hasattr(self.estimator, "decision_function"):
                return self.estimator.decision_function(Xs)
            p = self.estimator.predict_proba(Xs)[:, 1]
            return np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1 - 1e-9))
        return self.estimator.predict(Xs)

    def linear_coefficients(self) -> dict[str, float] | None:
        est = self.estimator
        if self.scaler is None or not hasattr(est, "coef_"):
            return None
        coef = np.ravel(est.coef_)
        return {f: float(c) for f, c in zip(self.features, coef)}


def task_of(model_name: str) -> str:
    return "classification" if model_name in CLASSIFICATION_MODELS else "regression"


def _classification_target(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(y) & (y != 0)
    return m, (y[m] > 0).astype(int)


def _logistic(c: float) -> LogisticRegression:
    """Inverse-regularisation parameter, compatible with old and new sklearn."""
    try:
        return LogisticRegression(alpha=1.0 / c, max_iter=2000, solver="lbfgs")
    except TypeError:  # older sklearn uses C
        return LogisticRegression(C=c, max_iter=2000, solver="lbfgs")


def fit_model(model_name: str, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
              features: list[str] | None = None, seed: int = 42,
              tune: bool = True) -> FittedModel:
    """Fit one model with optional validation-based hyper-parameter selection."""
    features = features or [f"f{i}" for i in range(X_train.shape[1])]
    task = task_of(model_name)
    Xtr = np.asarray(X_train, dtype=float)
    ytr = np.asarray(y_train, dtype=float)
    if task == "classification":
        mtr, ytr = _classification_target(ytr)
        Xtr = Xtr[mtr]
        if X_val is not None and y_val is not None:
            mva, yva = _classification_target(np.asarray(y_val, dtype=float))
            Xva = np.asarray(X_val, dtype=float)[mva]
        else:
            Xva, yva, mva = None, None, None
    else:
        good = np.isfinite(ytr)
        Xtr, ytr = Xtr[good], ytr[good]
        if X_val is not None and y_val is not None:
            yv = np.asarray(y_val, dtype=float)
            Xva, yva = np.asarray(X_val, dtype=float), yv
        else:
            Xva, yva = None, None

    use_val = Xva is not None and yva is not None and len(yva) > 0

    if model_name == "ols":
        scaler = StandardScaler().fit(Xtr)
        est = LinearRegression().fit(scaler.transform(Xtr), ytr)
        return FittedModel("ols", task, est, scaler, {}, features)

    if model_name in ("ridge", "lasso"):
        scaler = StandardScaler().fit(Xtr)
        Ztr = scaler.transform(Xtr)
        if model_name == "ridge":
            grid = [0.1, 1.0, 10.0, 100.0]
            make = lambda a: Ridge(alpha=a)  # noqa: E731
        else:
            grid = [1e-4, 1e-3, 1e-2, 1e-1]
            make = lambda a: Lasso(alpha=a, max_iter=20000, tol=1e-4)  # noqa: E731
        best_a = grid[1]
        if tune and use_val:
            best_loss = np.inf
            for a in grid:
                m = make(a).fit(Ztr, ytr)
                loss = mean_squared_error(yva, m.predict(scaler.transform(Xva)))
                if loss < best_loss:
                    best_loss = loss
                    best_a = a
        est = make(best_a).fit(Ztr, ytr)
        return FittedModel(model_name, task, est, scaler, {"alpha": best_a}, features)

    if model_name == "logit":
        scaler = StandardScaler().fit(Xtr)
        Ztr = scaler.transform(Xtr)
        best_c = 1.0
        if tune and use_val:
            best_loss = np.inf
            Zva = scaler.transform(Xva)
            for c in [0.01, 0.1, 1.0, 10.0]:
                m = _logistic(c).fit(Ztr, ytr)
                p = np.clip(m.predict_proba(Zva)[:, 1], 1e-9, 1 - 1e-9)
                loss = log_loss(yva, p, labels=[0, 1])
                if loss < best_loss:
                    best_loss = loss
                    best_c = c
        est = _logistic(best_c).fit(Ztr, ytr)
        return FittedModel("logit", task, est, scaler, {"C": best_c}, features)

    if model_name == "hgb_reg":
        params = dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=50,
                      l2_regularization=1.0, early_stopping=False, random_state=seed)
        if tune and use_val and len(yva) > 200:
            candidates = [
                dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=50, l2_regularization=1.0),
                dict(max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=50, l2_regularization=1.0),
                dict(max_iter=250, learning_rate=0.03, max_depth=5, min_samples_leaf=100, l2_regularization=5.0),
            ]
            best_loss, best_p = np.inf, params
            for cand in candidates:
                p = dict(cand, early_stopping=False, random_state=seed)
                m = HistGradientBoostingRegressor(**p).fit(Xtr, ytr)
                loss = mean_squared_error(yva, m.predict(Xva))
                if loss < best_loss:
                    best_loss, best_p = loss, p
            params = best_p
        est = HistGradientBoostingRegressor(**params).fit(Xtr, ytr)
        return FittedModel("hgb_reg", task, est, None, params, features)

    if model_name == "hgb_cls":
        params = dict(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=50,
                      l2_regularization=1.0, early_stopping=False, random_state=seed)
        if tune and use_val and len(yva) > 200:
            candidates = [
                dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=50, l2_regularization=1.0),
                dict(max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=50, l2_regularization=1.0),
                dict(max_iter=250, learning_rate=0.03, max_depth=5, min_samples_leaf=100, l2_regularization=5.0),
            ]
            best_loss, best_p = np.inf, params
            for cand in candidates:
                p = dict(cand, early_stopping=False, random_state=seed)
                m = HistGradientBoostingClassifier(**p).fit(Xtr, ytr)
                pr = np.clip(m.predict_proba(Xva)[:, 1], 1e-9, 1 - 1e-9)
                loss = log_loss(yva, pr, labels=[0, 1])
                if loss < best_loss:
                    best_loss, best_p = loss, p
            params = best_p
        est = HistGradientBoostingClassifier(**params).fit(Xtr, ytr)
        return FittedModel("hgb_cls", task, est, None, params, features)

    raise ValueError(f"unknown model {model_name!r}; available: {MODEL_NAMES}")
