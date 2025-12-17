# interpolator/backend/plot_pred_tracemalloc_bars.py
from __future__ import annotations

import argparse
import os
import tracemalloc
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from fivedreg.data import load_dataset
from fivedreg.model import MLPConfig, MLPRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (BASE_DIR / "../data/coursework_dataset.pkl").resolve()


def _stabilise_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _sample_rows(X: np.ndarray, y: np.ndarray, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    idx = rng.integers(0, X.shape[0], size=n)
    return X[idx].copy(), y[idx].copy()


def main() -> None:
    p = argparse.ArgumentParser(description="Prediction tracemalloc peak vs batch size (bar chart, fixed model).")
    p.add_argument("--train-n", type=int, default=10000, help="Train set size (train ONCE).")
    p.add_argument("--min-n", type=int, default=1000, help="Min prediction batch size.")
    p.add_argument("--max-n", type=int, default=15000, help="Max prediction batch size.")
    p.add_argument("--step", type=int, default=1000, help="Step for prediction batch sizes.")
    p.add_argument("--repeats", type=int, default=5, help="Repeats per N (mean used for bar height).")
    p.add_argument("--seed", type=int, default=42, help="Base seed.")
    p.add_argument("--out", type=Path, default=Path("./performance_outputs/pred_tracemalloc_bars.png"))
    args = p.parse_args()

    _stabilise_threads()

    # ---- load dataset ----
    X_full, y_full = load_dataset(DATA_PATH)
    X_full = np.asarray(X_full)
    y_full = np.asarray(y_full)

    rng = np.random.default_rng(args.seed)

    # ---- train ONCE: sample train-n, fit scaler on train, train model on scaled train ----
    X_train_raw, y_train = _sample_rows(X_full, y_full, args.train_n, rng)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)

    cfg = MLPConfig(
        hidden_dims=[64, 32, 16],
        learning_rate=1e-3,
        max_epochs=100,
        batch_size=128,
        weight_decay=0.0,
        device="cpu",
        verbose=False,
    )
    model = MLPRegressor(cfg)
    model.fit(X_train_scaled, y_train)

    # ---- prediction peaks vs batch size ----
    sizes = list(range(args.min_n, args.max_n + 1, args.step))
    peak_means_mb: List[float] = []
    peak_stds_mb: List[float] = []

    # warm-up (avoid first-call bias)
    _ = model.predict(X_train_scaled[: min(64, len(X_train_scaled))])

    for N in sizes:
        peaks = []
        for r in range(args.repeats):
            rrng = np.random.default_rng(args.seed + 10_000 * (r + 1) + N)
            X_batch_raw, _ = _sample_rows(X_full, y_full, N, rrng)

            # friend-style measurement window: transform + predict INSIDE tracemalloc
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                X_batch_scaled = scaler.transform(X_batch_raw)
                _ = model.predict(X_batch_scaled)
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            peaks.append(peak_bytes / (1024**2))

        mu = float(np.mean(peaks))
        sd = float(np.std(peaks, ddof=1)) if len(peaks) > 1 else 0.0
        peak_means_mb.append(mu)
        peak_stds_mb.append(sd)

        print(f"N={N:5d} | pred tracemalloc peak = {mu:.4f} ± {sd:.4f} MB")

    # ---- ONE bar chart (like your previous style) ----
    args.out.parent.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.bar(x, peak_means_mb, color="tab:orange")  # no custom color: keep default
    ax.set_xlabel("Prediction batch size (N)")
    ax.set_ylabel("Peak Python memory (MB, tracemalloc)")
    ax.set_title("Prediction memory usage vs batch size (fixed trained model)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in sizes], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)

    print(f"\nSaved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
