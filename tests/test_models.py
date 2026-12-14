"""Model registry smoke tests across all six estimators."""
from __future__ import annotations

import numpy as np
import pytest

from mlab.models.registry import MODEL_NAMES, fit_model, task_of
from mlab.micro.features import FEATURE_SETS


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_model_fits_and_predicts(model, synthetic_bars):
    cols = FEATURE_SETS["micro"]
    df = synthetic_bars.dropna(subset=["fwd_ret_5"]).reset_index(drop=True)
    n = len(df)
    tr, va = slice(0, int(n * 0.7)), slice(int(n * 0.7), int(n * 0.85))
    te = slice(int(n * 0.85), n)
    X = df[cols].to_numpy(float)
    y = df["fwd_ret_5"].to_numpy(float)
    fitted = fit_model(model, X[tr], y[tr], X[va], y[va], features=cols, tune=True)
    pred = fitted.predict(X[te])
    assert pred.shape == (n - te.start,)
    assert np.isfinite(pred).all()
    assert task_of(model) in ("regression", "classification")
    assert fitted.name == model


def test_linear_coefficients_are_named(synthetic_bars):
    cols = FEATURE_SETS["ofi"]
    X = synthetic_bars[cols].to_numpy(float)
    y = synthetic_bars["fwd_ret_5"].to_numpy(float)
    fitted = fit_model("ridge", X[:1200], y[:1200], X[1200:1500], y[1200:1500],
                       features=cols, tune=True)
    coefs = fitted.linear_coefficients()
    assert coefs is not None
    assert set(coefs) == set(cols)


def test_classification_returns_continuous_score(synthetic_bars):
    cols = FEATURE_SETS["ofi"]
    X = synthetic_bars[cols].to_numpy(float)
    y = synthetic_bars["fwd_ret_5"].to_numpy(float)
    fitted = fit_model("logit", X[:1200], y[:1200], X[1200:1500], y[1200:1500],
                       features=cols, tune=True)
    p = fitted.predict(X[1500:1800])
    assert len(np.unique(np.round(p, 6))) > 20


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        fit_model("not_a_model", np.zeros((20, 2)), np.zeros(20))
