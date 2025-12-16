from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DataSplits:
    """
    Container for train/validation/test splits and the fitted scaler.

    Attributes
    ----------
    X_train, X_val, X_test : (N, 5) np.ndarray
        Standardised feature matrices.
    y_train, y_val, y_test : (N,) np.ndarray
        Target vectors (not standardised).
    scaler : StandardScaler
        Fitted scaler that can be reused on new data.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def _extract_X_y(obj: Union[dict, tuple, list]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Internal helper: try to get (X, y) from a few common dataset formats.

    Supported formats
    -----------------
    - dict with keys "X" and "y"
    - dict with keys "data" and "target"
    - (X, y) tuple or list
    """
    if isinstance(obj, dict):
        if "X" in obj and "y" in obj:
            X = obj["X"]
            y = obj["y"]
        elif "data" in obj and "target" in obj:
            X = obj["data"]
            y = obj["target"]
        else:
            raise KeyError(
                "Dataset dict must contain both ('X','y') or ('data','target') keys."
            )
    elif isinstance(obj, (tuple, list)) and len(obj) == 2:
        X, y = obj
    else:
        raise ValueError(
            "Unsupported dataset format: expected dict or (X, y) tuple/list."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    return X, y


def load_dataset(filepath: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a 5D regression dataset from a pickled file.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Path to a .pkl file. The pickle is expected to contain either:
        - a dict with keys 'X' and 'y' (or 'data' and 'target'), or
        - a 2-tuple/list (X, y).

    Returns
    -------
    X : np.ndarray of shape (N, 5)
        Feature matrix (float32), with missing values imputed.
    y : np.ndarray of shape (N,)
        Target vector (float32), with missing values imputed.

    Raises
    ------
    ValueError
        If the file cannot be interpreted as (X, y) with 5 features.
    """

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open("rb") as f:
        obj = pickle.load(f)

    X, y = _extract_X_y(obj)

    # ---- basic shape validation ----
    if X.ndim != 2:
        raise ValueError(f"Expected X to be 2D, got shape {X.shape!r}")
    if X.shape[1] != 5:
        raise ValueError(
            f"Expected X to have 5 features, got shape {X.shape!r}"
        )
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"X and y must have the same number of samples, "
            f"got {X.shape[0]} and {y.shape[0]}"
        )

    # ---- handle missing values (NaNs) ----
    # For X: column-wise mean imputation
    if np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = col_means[inds[1]]

    # For y: impute with global mean
    if np.isnan(y).any():
        y_mean = float(np.nanmean(y))
        y = np.where(np.isnan(y), y_mean, y)

    return X, y


def split_and_standardize(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> DataSplits:
    """
    Split data into train/validation/test sets and standardise features.

    Standardisation (zero mean, unit variance) is fitted on the *training* data
    only and applied to validation and test sets to avoid data leakage.

    Parameters
    ----------
    X : (N, 5) array
        Feature matrix.
    y : (N,) array
        Target vector.
    val_size : float
        Fraction of the full dataset reserved for validation.
    test_size : float
        Fraction of the full dataset reserved for test.
    random_state : int
        Seed controlling the random shuffling in the splits.

    Returns
    -------
    DataSplits
        Dataclass containing standardised X_* splits, y_* and the fitted scaler.
    """
    if not (0.0 < val_size < 1.0 and 0.0 < test_size < 1.0):
        raise ValueError("val_size and test_size must be in (0, 1).")
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must sum to less than 1.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    # 1) firstly get test set
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # 2) Divide the remaining portion by val 
    #    to ensure the overall proportion is val_size.
    val_fraction_tmp = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp,
        y_tmp,
        test_size=val_fraction_tmp,
        random_state=random_state,
        shuffle=True,
    )

    # 3) use statistic information of training to do standardisation
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_val_std = scaler.transform(X_val)
    X_test_std = scaler.transform(X_test)

    return DataSplits(
        X_train=X_train_std,
        y_train=y_train,
        X_val=X_val_std,
        y_val=y_val,
        X_test=X_test_std,
        y_test=y_test,
        scaler=scaler,
    )
