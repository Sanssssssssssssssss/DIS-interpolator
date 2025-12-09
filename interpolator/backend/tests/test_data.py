# interpolator/backend/tests/test_data.py
import pickle
from pathlib import Path

import numpy as np
import pytest

from fivedreg.data import load_dataset, split_and_standardize, DataSplits


def _make_dummy_dataset(tmp_path: Path, n: int = 20, d: int = 5) -> Path:
    """Generate a small .pkl dataset in the temporary directory.."""
    X = np.random.randn(n, d)
    y = np.random.randn(n)
    data = {"X": X, "y": y}

    pkl_path = tmp_path / "dummy_dataset.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(data, f)
    return pkl_path


def test_load_dataset_happy_path(tmp_path):
    pkl_path = _make_dummy_dataset(tmp_path, n=20, d=5)

    X, y = load_dataset(str(pkl_path))

    assert X.shape == (20, 5)
    assert y.shape == (20,)
    assert X.dtype == np.float64 or np.issubdtype(X.dtype, np.floating)
    assert y.dtype == np.float64 or np.issubdtype(y.dtype, np.floating)


def test_load_dataset_missing_keys_raises(tmp_path):
    # only x, missing y
    X = np.random.randn(10, 5)
    bad_path = tmp_path / "bad.pkl"
    with bad_path.open("wb") as f:
        pickle.dump({"X": X}, f)

    with pytest.raises(KeyError):
        load_dataset(str(bad_path))


def test_load_dataset_wrong_shape_raises(tmp_path):
    # X is not (N,5), but (N,4).
    X = np.random.randn(10, 4)
    y = np.random.randn(10)
    bad_path = tmp_path / "bad_shape.pkl"
    with bad_path.open("wb") as f:
        pickle.dump({"X": X, "y": y}, f)

    with pytest.raises(ValueError):
        load_dataset(str(bad_path))


def test_split_and_standardize_shapes_and_stats(tmp_path):
    pkl_path = _make_dummy_dataset(tmp_path, n=100, d=5)
    X, y = load_dataset(str(pkl_path))

    splits: DataSplits = split_and_standardize(
        X,
        y,
        val_size=0.1,
        test_size=0.2,
        random_state=42,
    )

    # Shape matches
    assert splits.X_train.shape[0] + splits.X_val.shape[0] + splits.X_test.shape[0] == 100
    assert splits.X_train.shape[1] == 5
    assert splits.X_val.shape[1] == 5
    assert splits.X_test.shape[1] == 5

    assert splits.y_train.shape == (splits.X_train.shape[0],)
    assert splits.y_val.shape == (splits.X_val.shape[0],)
    assert splits.y_test.shape == (splits.X_test.shape[0],)

    # After standardizing the training set, 
    # the mean ≈ 0 and the variance ≈ 1.
    train_mean = splits.X_train.mean(axis=0)
    train_std = splits.X_train.std(axis=0)

    assert np.allclose(train_mean, 0.0, atol=1e-7)
    assert np.all(train_std > 0.0)
    assert np.allclose(train_std, 1.0, atol=1e-6)


def test_split_and_standardize_invalid_sizes_raises(tmp_path):
    pkl_path = _make_dummy_dataset(tmp_path, n=50, d=5)
    X, y = load_dataset(str(pkl_path))

    # val_size + test_size can not >= 1
    with pytest.raises(ValueError):
        split_and_standardize(X, y, val_size=0.7, test_size=0.4, random_state=0)
