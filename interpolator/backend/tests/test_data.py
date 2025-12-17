# interpolator/backend/tests/test_data.py
import pickle
from pathlib import Path

import numpy as np
import pytest

from fivedreg.data import DataSplits, _extract_X_y, load_dataset, split_and_standardize


def _dump_pickle(tmp_path: Path, obj, name: str = "ds.pkl") -> Path:
    p = tmp_path / name
    with p.open("wb") as f:
        pickle.dump(obj, f)
    return p


def _make_xy(n: int = 50, d: int = 5, seed: int = 0, *, with_nans: bool = False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    if with_nans:
        X[0, 1] = np.nan
        X[2, 4] = np.nan
        y[3] = np.nan
    return X, y


@pytest.mark.parametrize(
    "obj_builder",
    [
        lambda X, y: {"X": X, "y": y},
        lambda X, y: {"data": X, "target": y},
        lambda X, y: (X, y),
        lambda X, y: [X, y],
    ],
)
def test_extract_X_y_supported_formats(obj_builder):
    X, y = _make_xy(n=10, d=5, seed=1)
    obj = obj_builder(X, y)
    X2, y2 = _extract_X_y(obj)
    assert X2.shape == (10, 5)
    assert y2.shape == (10,)
    assert X2.dtype == np.float32
    assert y2.dtype == np.float32


def test_extract_X_y_unsupported_format_raises():
    with pytest.raises(ValueError):
        _extract_X_y("not a dataset")


def test_load_dataset_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.pkl")


@pytest.mark.parametrize(
    "obj",
    [
        {"X": np.random.randn(10, 5)},                 # missing y
        {"data": np.random.randn(10, 5)},              # missing target
        {"X": np.random.randn(10, 5), "y": np.random.randn(9)},  # length mismatch
    ],
)
def test_load_dataset_bad_keys_or_mismatch_raises(tmp_path, obj):
    p = _dump_pickle(tmp_path, obj, "bad.pkl")
    # missing keys => KeyError from _extract_X_y; mismatch => ValueError later
    with pytest.raises((KeyError, ValueError)):
        load_dataset(p)


def test_load_dataset_wrong_feature_dim_raises(tmp_path):
    X = np.random.randn(10, 4)
    y = np.random.randn(10)
    p = _dump_pickle(tmp_path, {"X": X, "y": y}, "bad_shape.pkl")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_load_dataset_X_not_2d_raises(tmp_path):
    X = np.random.randn(10)  # 1D
    y = np.random.randn(10)
    p = _dump_pickle(tmp_path, {"X": X, "y": y}, "bad_ndim.pkl")
    with pytest.raises(ValueError):
        load_dataset(p)


@pytest.mark.parametrize("container_kind", ["dict_xy", "dict_dt", "tuple", "list"])
def test_load_dataset_accepts_multiple_pickled_formats(tmp_path, container_kind):
    X, y = _make_xy(n=20, d=5, seed=2)
    if container_kind == "dict_xy":
        obj = {"X": X, "y": y}
    elif container_kind == "dict_dt":
        obj = {"data": X, "target": y}
    elif container_kind == "tuple":
        obj = (X, y)
    else:
        obj = [X, y]

    p = _dump_pickle(tmp_path, obj, "ok.pkl")
    X2, y2 = load_dataset(p)
    assert X2.shape == (20, 5)
    assert y2.shape == (20,)
    assert X2.dtype == np.float32
    assert y2.dtype == np.float32


def test_load_dataset_imputes_nans(tmp_path):
    X, y = _make_xy(n=30, d=5, seed=3, with_nans=True)
    p = _dump_pickle(tmp_path, {"X": X, "y": y}, "nan.pkl")
    X2, y2 = load_dataset(p)
    assert np.isfinite(X2).all()
    assert np.isfinite(y2).all()


def test_split_and_standardize_shapes_and_train_stats(tmp_path):
    X, y = _make_xy(n=100, d=5, seed=4)
    splits: DataSplits = split_and_standardize(
        X, y, val_size=0.1, test_size=0.2, random_state=42
    )

    assert splits.X_train.shape[1] == 5
    assert splits.X_val.shape[1] == 5
    assert splits.X_test.shape[1] == 5

    assert splits.y_train.shape == (splits.X_train.shape[0],)
    assert splits.y_val.shape == (splits.X_val.shape[0],)
    assert splits.y_test.shape == (splits.X_test.shape[0],)

    # training set standardised => mean ~0, std ~1
    train_mean = splits.X_train.mean(axis=0)
    train_std = splits.X_train.std(axis=0)
    assert np.allclose(train_mean, 0.0, atol=1e-6)
    assert np.allclose(train_std, 1.0, atol=1e-5)


def test_split_and_standardize_is_deterministic_with_same_seed():
    X, y = _make_xy(n=120, d=5, seed=5)
    s1 = split_and_standardize(X, y, val_size=0.1, test_size=0.2, random_state=7)
    s2 = split_and_standardize(X, y, val_size=0.1, test_size=0.2, random_state=7)
    assert np.allclose(s1.X_train, s2.X_train)
    assert np.allclose(s1.y_train, s2.y_train)
    assert np.allclose(s1.X_val, s2.X_val)
    assert np.allclose(s1.X_test, s2.X_test)


@pytest.mark.parametrize(
    "val_size,test_size",
    [
        (0.0, 0.1),
        (0.1, 0.0),
        (-0.1, 0.2),
        (0.2, 1.0),
        (0.6, 0.4),   # sum >= 1
        (0.9, 0.2),   # sum >= 1
    ],
)
def test_split_and_standardize_invalid_sizes_raises(val_size, test_size):
    X, y = _make_xy(n=50, d=5, seed=6)
    with pytest.raises(ValueError):
        split_and_standardize(X, y, val_size=val_size, test_size=test_size, random_state=0)
