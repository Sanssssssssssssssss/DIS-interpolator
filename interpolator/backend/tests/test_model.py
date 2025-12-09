# interpolator/backend/tests/test_model.py
import numpy as np

from fivedreg.model import MLPConfig, MLPRegressor


def _make_linear_regression_data(n: int = 200, d: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=d)
    y = X @ true_w  # Linear regression task
    return X, y


def test_mlp_regressor_fit_and_predict():
    X, y = _make_linear_regression_data(n=200, d=5, seed=0)

    config = MLPConfig(
        input_dim=5,
        hidden_dims=(16, 8),
        output_dim=1,
        learning_rate=1e-2,
        max_epochs=30,      # make time shorter in the test.
        batch_size=32,
        device="cpu",
        verbose=False,
        weight_decay=0.0,
    )

    model = MLPRegressor(config)

    history = model.fit(X, y)
    assert len(history) == config.max_epochs

    # Ensure that the loss decreases 
    # (the last one is less than the first one).）
    first_loss = history[0]
    last_loss = history[-1]
    assert last_loss < first_loss

    # Prediction dimension is correct
    y_pred = model.predict(X)
    assert y_pred.shape == y.shape


def test_mlp_regressor_predict_before_fit_raises():
    X, _ = _make_linear_regression_data(n=10, d=5, seed=1)

    config = MLPConfig(
        input_dim=5,
        hidden_dims=(8,),
        output_dim=1,
        learning_rate=1e-2,
        max_epochs=1,
        batch_size=10,
        device="cpu",
        verbose=False,
        weight_decay=0.0,
    )

    model = MLPRegressor(config)

    import pytest

    with pytest.raises(RuntimeError):
        model.predict(X)
