# interpolator/backend/tests/test_model.py
import numpy as np
import pytest
import torch

from fivedreg.model import MLPConfig, MLPRegressor


def _make_linear_regression_data(n: int = 80, d: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    true_w = rng.normal(size=d).astype(np.float32)
    y = (X @ true_w).astype(np.float32)
    return X, y


def test_mlp_regressor_predict_before_fit_raises():
    X, _ = _make_linear_regression_data(n=10, d=5, seed=1)
    model = MLPRegressor(MLPConfig(hidden_dims=(8,), max_epochs=1, batch_size=10))
    with pytest.raises(RuntimeError):
        model.predict(X)


def test_fit_returns_history_and_predict_shape():
    X, y = _make_linear_regression_data(n=100, d=5, seed=2)
    cfg = MLPConfig(hidden_dims=(16, 8), max_epochs=3, batch_size=32, learning_rate=1e-2)
    model = MLPRegressor(cfg)
    hist = model.fit(X, y)
    assert isinstance(hist, list)
    assert len(hist) == cfg.max_epochs

    y_pred = model.predict(X)
    assert y_pred.shape == y.shape
    assert np.isfinite(y_pred).all()


def test_parameters_change_after_training():
    X, y = _make_linear_regression_data(n=80, d=5, seed=3)
    cfg = MLPConfig(hidden_dims=(8,), max_epochs=1, batch_size=40, learning_rate=1e-2)
    model = MLPRegressor(cfg)

    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.fit(X, y)
    after = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # at least one parameter tensor should differ
    assert any(not torch.equal(before[k], after[k]) for k in before.keys())


def test_fit_accepts_torch_tensors():
    X = torch.randn(60, 5)
    y = torch.randn(60)
    cfg = MLPConfig(hidden_dims=(8,), max_epochs=2, batch_size=16, learning_rate=1e-2)
    model = MLPRegressor(cfg)
    hist = model.fit(X, y)
    assert len(hist) == 2
    pred = model.predict(X)
    assert pred.shape == (60,)
    assert np.isfinite(pred).all()


def test_fit_epochs_override_changes_history_length():
    X, y = _make_linear_regression_data(n=60, d=5, seed=4)
    cfg = MLPConfig(hidden_dims=(8,), max_epochs=999, batch_size=20, learning_rate=1e-2)
    model = MLPRegressor(cfg)
    hist = model.fit(X, y, epochs=2)
    assert len(hist) == 2


def test_hidden_dims_empty_is_linear_model():
    X, y = _make_linear_regression_data(n=50, d=5, seed=5)
    cfg = MLPConfig(hidden_dims=(), max_epochs=2, batch_size=25, learning_rate=1e-2)
    model = MLPRegressor(cfg)
    hist = model.fit(X, y)
    assert len(hist) == 2
    pred = model.predict(X)
    assert pred.shape == (50,)


def test_batch_size_larger_than_dataset_still_works():
    X, y = _make_linear_regression_data(n=20, d=5, seed=6)
    cfg = MLPConfig(hidden_dims=(8,), max_epochs=1, batch_size=999, learning_rate=1e-2)
    model = MLPRegressor(cfg)
    hist = model.fit(X, y)
    assert len(hist) == 1
    pred = model.predict(X)
    assert pred.shape == (20,)
