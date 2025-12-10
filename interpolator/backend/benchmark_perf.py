# interpolator/backend/benchmark_perf.py

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
from sklearn.metrics import mean_squared_error, r2_score

from fivedreg.data import load_dataset, split_and_standardize
from fivedreg.model import MLPConfig, MLPRegressor


DATA_PATH = Path("../data/coursework_dataset.pkl")


@dataclass
class BenchmarkResult:
    n_samples: int

    # timing
    train_time_s: float
    time_per_epoch_s: float
    pred_time_s: float
    pred_time_per_sample_us: float  # microseconds

    # error metrics
    train_rmse: float
    val_rmse: float
    test_rmse: float
    test_r2: float

    # number of model parameters
    n_params: int

    # memory usage
    mem_train_mb: float
    mem_pred_mb: float


def _current_mem_mb() -> float:
    """Get current process RSS in MB."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024**2)


def make_datasets() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Load full dataset and build 1k/5k/10k variants.

    Returns
    -------
    dict: keys = N, values = (X, y)
    """
    X, y = load_dataset(DATA_PATH)

    n_full = X.shape[0]
    assert n_full >= 5000, f"Expected at least 5000 samples, got {n_full}"

    rng = np.random.RandomState(0)
    idx_perm = rng.permutation(n_full)

    # 5k: first 5000
    X_5k = X[idx_perm[:5000]]
    y_5k = y[idx_perm[:5000]]

    # 1k: first 1000
    X_1k = X_5k[:1000]
    y_1k = y_5k[:1000]

    # 10k: repeat 5k 
    X_10k = np.concatenate([X_5k, X_5k], axis=0)
    y_10k = np.concatenate([y_5k, y_5k], axis=0)

    return {
        1000: (X_1k, y_1k),
        5000: (X_5k, y_5k),
        10000: (X_10k, y_10k),
    }


def run_benchmark() -> list[BenchmarkResult]:
    datasets = make_datasets()

    config = MLPConfig(
        hidden_dims=[64, 32, 16],
        learning_rate=1e-3,
        max_epochs=100,
        batch_size=128,
        weight_decay=0.0,
        device="cpu",
        verbose=False,
    )

    results: list[BenchmarkResult] = []

    for n_samples, (X_all, y_all) in datasets.items():
        print(f"\n=== Benchmark for N = {n_samples} ===")

        # Use the same split function to maintain logical consistency.
        splits = split_and_standardize(
            X_all,
            y_all,
            test_size=0.1,
            val_size=0.1,
            random_state=0,
        )

        model = MLPRegressor(config)

        # Number of model parameters
        n_params = sum(p.numel() for p in model.parameters())

        # ---- Training Time & Memory ----
        mem_before_train = _current_mem_mb()
        t0 = time.perf_counter()
        _ = model.fit(splits.X_train, splits.y_train)
        t1 = time.perf_counter()
        mem_after_train = _current_mem_mb()

        train_time = t1 - t0
        time_per_epoch = train_time / config.max_epochs
        mem_train = mem_after_train - mem_before_train

        # ---- Prediction Time & Memory on test set ----
        n_test = splits.X_test.shape[0]

        mem_before_pred = _current_mem_mb()
        t2 = time.perf_counter()
        y_pred_test = model.predict(splits.X_test)
        t3 = time.perf_counter()
        mem_after_pred = _current_mem_mb()

        pred_time = t3 - t2
        mem_pred = mem_after_pred - mem_before_pred
        pred_time_per_sample_us = (pred_time / max(n_test, 1)) * 1e6

        # ---- error benchmark ----
        y_pred_train = model.predict(splits.X_train)
        y_pred_val = model.predict(splits.X_val)

        train_mse = mean_squared_error(splits.y_train, y_pred_train)
        train_rmse = float(np.sqrt(train_mse))

        val_mse = mean_squared_error(splits.y_val, y_pred_val)
        val_rmse = float(np.sqrt(val_mse))

        test_mse = mean_squared_error(splits.y_test, y_pred_test)
        test_rmse = float(np.sqrt(test_mse))

        test_r2 = r2_score(splits.y_test, y_pred_test)

        res = BenchmarkResult(
            n_samples=n_samples,
            train_time_s=train_time,
            time_per_epoch_s=time_per_epoch,
            pred_time_s=pred_time,
            pred_time_per_sample_us=pred_time_per_sample_us,
            train_rmse=train_rmse,
            val_rmse=val_rmse,
            test_rmse=test_rmse,
            test_r2=test_r2,
            n_params=n_params,
            mem_train_mb=mem_train,
            mem_pred_mb=mem_pred,
        )
        results.append(res)

        # Output human-readable results
        print(
            f"Samples: {n_samples:5d} | params: {n_params:6d} | "
            f"train: {train_time:6.2f}s ({time_per_epoch*1000:5.1f} ms/epoch) | "
            f"pred: {pred_time*1000:6.3f} ms "
            f"({pred_time_per_sample_us:6.2f} µs/sample)"
        )
        print(
            f"  RMSE -> train: {train_rmse:.4f}, "
            f"val: {val_rmse:.4f}, test: {test_rmse:.4f}, "
            f"R²(test): {test_r2:.4f}"
        )
        print(
            f"  Δmem -> train: {mem_train:.2f} MB, "
            f"pred: {mem_pred:.2f} MB"
        )

    return results


if __name__ == "__main__":
    run_benchmark()
