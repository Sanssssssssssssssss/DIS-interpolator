# interpolator/backend/benchmark_perf.py
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import threading
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import psutil
from sklearn.metrics import mean_squared_error, r2_score

from fivedreg.data import load_dataset, split_and_standardize
from fivedreg.model import MLPConfig, MLPRegressor


# NOTE: this file lives in interpolator/backend/, so ../data points to interpolator/data/
BASE_DIR = Path(__file__).resolve().parent  # .../interpolator/backend
DATA_PATH = (BASE_DIR / "../data/coursework_dataset.pkl").resolve()



@dataclass
class BenchmarkResult:
    n_samples: int
    rep: int

    train_time_s: float
    time_per_epoch_ms: float
    pred_time_ms: float
    pred_time_per_sample_us: float

    train_rmse: float
    val_rmse: float
    test_rmse: float
    test_r2: float

    n_params: int

    mem_train_mb: float
    mem_pred_mb: float
    py_train_mb: float
    py_pred_mb: float


def _current_mem_mb() -> float:
    """Get current process RSS in MB."""
    proc = psutil.Process(os.getpid())
    return proc.memory_info().rss / (1024**2)

def _measure_peaks(fn, *, interval_s: float = 0.005):
    """
    Run fn() once and measure peak memory during its execution.

    Returns
    -------
    rss_peak_delta_mb : float
        Peak increase in process RSS (MB) during fn.
    py_peak_mb : float
        Peak Python allocation tracked by tracemalloc during fn (MB).
        Note: does NOT include native allocations (numpy/torch C-heap).
    out : Any
        Return value of fn().
    """
    proc = psutil.Process(os.getpid())

    # --- RSS baseline/peak via sampling thread ---
    baseline_rss = proc.memory_info().rss / (1024**2)
    peak_rss = baseline_rss
    stop = threading.Event()

    def sampler():
        nonlocal peak_rss
        while not stop.is_set():
            rss = proc.memory_info().rss / (1024**2)
            if rss > peak_rss:
                peak_rss = rss
            stop.wait(interval_s)

    # --- Python peak via tracemalloc (Python allocations only) ---
    tracemalloc.start()
    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        out = fn()
        _, py_peak_bytes = tracemalloc.get_traced_memory()
    finally:
        stop.set()
        t.join()
        tracemalloc.stop()

    rss_peak_delta_mb = peak_rss - baseline_rss
    py_peak_mb = py_peak_bytes / (1024**2)
    return rss_peak_delta_mb, py_peak_mb, out




def _stabilise_threads() -> None:
    """
    Reduce run-to-run noise by limiting thread pools (OpenMP / MKL / PyTorch).
    This can significantly improve timing reproducibility.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSE."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _count_params(model: MLPRegressor) -> int:
    """
    Count parameters robustly.

    Works if MLPRegressor either:
    - subclasses nn.Module and exposes .parameters(), or
    - stores the torch model in .net/.model attributes.
    """
    if hasattr(model, "parameters"):
        try:
            return int(sum(p.numel() for p in model.parameters()))
        except Exception:
            pass

    for attr in ("net", "model"):
        if hasattr(model, attr):
            obj = getattr(model, attr)
            if hasattr(obj, "parameters"):
                try:
                    return int(sum(p.numel() for p in obj.parameters()))
                except Exception:
                    pass

    return -1


def _make_dataset_of_size(
    X_full: np.ndarray,
    y_full: np.ndarray,
    N: int,
    *,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a dataset of size N by sampling from the full dataset (with replacement).

    This avoids weird behaviour where some "sizes" are made by duplication of a
    smaller subset, and makes scaling experiments more statistically consistent.
    """
    idx = rng.integers(0, X_full.shape[0], size=N)
    return X_full[idx].copy(), y_full[idx].copy()


def _warmup_run(model: MLPRegressor, splits, n_warm: int = 256) -> None:
    """
    Short warm-up training on a small subset to trigger initialisation / allocator warm-up.
    This is NOT included in reported timings.
    """
    n = min(n_warm, len(splits.X_train))
    if n <= 1:
        return
    _ = model.fit(splits.X_train[:n], splits.y_train[:n])


def _run_one(
    n_samples: int,
    X_full: np.ndarray,
    y_full: np.ndarray,
    *,
    cfg: MLPConfig,
    rep: int,
    seed: int,
    quiet: bool,
) -> BenchmarkResult:
    """
    Run one benchmark instance for a given dataset size N.
    Measures training time, prediction latency, RSS deltas, and accuracy metrics.
    """
    rng = np.random.default_rng(seed)

    # --- Build dataset of size N (sampling with replacement) ---
    X_all, y_all = _make_dataset_of_size(X_full, y_full, n_samples, rng=rng)

    # --- Split and standardise ---
    splits = split_and_standardize(
        X_all,
        y_all,
        test_size=0.1,
        val_size=0.1,
        random_state=seed,
    )

    # --- Fresh model per run ---
    model = MLPRegressor(cfg)
    n_params = _count_params(model)

    # Warm-up (not measured), then reset to ensure clean timing
    _warmup_run(model, splits, n_warm=256)
    model = MLPRegressor(cfg)


    # ---- Training time & memory (peak RSS + tracemalloc) ----
    gc.collect()
    t0 = time.perf_counter()
    mem_train_mb, py_train_mb, _ = _measure_peaks(lambda: model.fit(splits.X_train, splits.y_train))
    t1 = time.perf_counter()

    train_time_s = t1 - t0
    time_per_epoch_ms = (train_time_s / max(cfg.max_epochs, 1)) * 1000.0



    # ---- Prediction time & memory (peak RSS + tracemalloc) ----
    n_test = int(splits.X_test.shape[0])
    gc.collect()

    t2 = time.perf_counter()
    mem_pred_mb, py_pred_mb, y_pred_test = _measure_peaks(lambda: model.predict(splits.X_test))
    t3 = time.perf_counter()

    pred_time_s = t3 - t2
    pred_time_ms = pred_time_s * 1000.0
    pred_time_per_sample_us = (pred_time_s / max(n_test, 1)) * 1e6



    # ---- Metrics ----
    y_pred_train = model.predict(splits.X_train)
    y_pred_val = model.predict(splits.X_val)

    train_rmse = _rmse(splits.y_train, y_pred_train)
    val_rmse = _rmse(splits.y_val, y_pred_val)
    test_rmse = _rmse(splits.y_test, y_pred_test)
    test_r2 = float(r2_score(splits.y_test, y_pred_test))

    res = BenchmarkResult(
        n_samples=n_samples,
        rep=rep,
        train_time_s=train_time_s,
        time_per_epoch_ms=time_per_epoch_ms,
        pred_time_ms=pred_time_ms,
        pred_time_per_sample_us=pred_time_per_sample_us,
        train_rmse=train_rmse,
        val_rmse=val_rmse,
        test_rmse=test_rmse,
        test_r2=test_r2,
        n_params=n_params,
        mem_train_mb=mem_train_mb,
        mem_pred_mb=mem_pred_mb,
        py_train_mb=py_train_mb,
        py_pred_mb=py_pred_mb,
    )

    if not quiet:
        print(f"\n=== Benchmark for N = {n_samples} (rep {rep}) ===")
        print(
            f"Samples: {res.n_samples:5d} | params: {res.n_params:6d} | "
            f"train: {res.train_time_s:6.2f}s ({res.time_per_epoch_ms:6.1f} ms/epoch) | "
            f"pred: {res.pred_time_ms:6.3f} ms "
            f"({res.pred_time_per_sample_us:6.2f} µs/sample)"
        )
        print(
            f"  RMSE -> train: {res.train_rmse:.4f}, "
            f"val: {res.val_rmse:.4f}, test: {res.test_rmse:.4f}, "
            f"R²(test): {res.test_r2:.4f}"
        )
        print(
            f"  Δmem(RSS peak) -> train: {res.mem_train_mb:.4f} MB, pred: {res.mem_pred_mb:.4f} MB | "
            f"Python peak(tracemalloc) -> train: {res.py_train_mb:.4f} MB, pred: {res.py_pred_mb:.4f} MB"
        )

    return res


def _summarise(results: List[BenchmarkResult]) -> List[Dict[str, float]]:
    """
    Compute mean/std per dataset size for key metrics.
    Returns a list of dicts sorted by N.
    """
    sizes = sorted({r.n_samples for r in results})
    out: List[Dict[str, float]] = []

    for N in sizes:
        grp = [r for r in results if r.n_samples == N]

        def mean_std(vals: List[float]) -> Tuple[float, float]:
            arr = np.asarray(vals, dtype=float)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            return mu, sd

        train_mu, train_sd = mean_std([r.train_time_s for r in grp])
        epoch_mu, epoch_sd = mean_std([r.time_per_epoch_ms for r in grp])
        pred_mu, pred_sd = mean_std([r.pred_time_ms for r in grp])
        rmse_mu, rmse_sd = mean_std([r.test_rmse for r in grp])
        r2_mu, r2_sd = mean_std([r.test_r2 for r in grp])

        mem_train_mu, mem_train_sd = mean_std([r.mem_train_mb for r in grp])
        mem_pred_mu, mem_pred_sd = mean_std([r.mem_pred_mb for r in grp])
        py_train_mu, py_train_sd = mean_std([r.py_train_mb for r in grp])
        py_pred_mu, py_pred_sd = mean_std([r.py_pred_mb for r in grp])

        out.append(
            {
                "n_samples": float(N),

                "train_time_mean_s": train_mu,
                "train_time_std_s": train_sd,
                "epoch_time_mean_ms": epoch_mu,
                "epoch_time_std_ms": epoch_sd,

                "pred_time_mean_ms": pred_mu,
                "pred_time_std_ms": pred_sd,

                "test_rmse_mean": rmse_mu,
                "test_rmse_std": rmse_sd,
                "test_r2_mean": r2_mu,
                "test_r2_std": r2_sd,

                # RSS peak deltas (MB)
                "mem_train_mean_mb": mem_train_mu,
                "mem_train_std_mb": mem_train_sd,
                "mem_pred_mean_mb": mem_pred_mu,
                "mem_pred_std_mb": mem_pred_sd,

                # tracemalloc peaks (MB) (Python allocations only)
                "py_train_mean_mb": py_train_mu,
                "py_train_std_mb": py_train_sd,
                "py_pred_mean_mb": py_pred_mu,
                "py_pred_std_mb": py_pred_sd,
            }
        )

    return out



def _write_csv(path: Path, results: List[BenchmarkResult]) -> None:
    import csv

    fieldnames = list(asdict(results[0]).keys()) if results else []
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def _write_json(path: Path, payload: Dict) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _plot_scaling(summary: List[Dict[str, float]], outdir: Path) -> None:
    """
    Save:
    - training time vs N (with error bars)
    - accuracy scaling: RMSE + R² (with error bars)
    - Python peak memory (tracemalloc) vs N as grouped bars (NO error bars)
    Also saves a combined 2-row subplot figure (time + accuracy).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # ---- colours ----
    C_TRAIN = "tab:blue"     # you asked: train-time back to blue
    C_RMSE  = "tab:blue"
    C_R2    = "tab:orange"

    C_MEM_TRAIN = "tab:blue"
    C_MEM_PRED  = "tab:orange"

    N = np.array([d["n_samples"] for d in summary], dtype=float)

    train_mu = np.array([d["train_time_mean_s"] for d in summary], dtype=float)
    train_sd = np.array([d["train_time_std_s"] for d in summary], dtype=float)

    rmse_mu = np.array([d["test_rmse_mean"] for d in summary], dtype=float)
    rmse_sd = np.array([d["test_rmse_std"] for d in summary], dtype=float)
    r2_mu   = np.array([d["test_r2_mean"] for d in summary], dtype=float)
    r2_sd   = np.array([d["test_r2_std"] for d in summary], dtype=float)

    # NEW: python peak memory from tracemalloc (mean only, no error bars)
    py_train_mu = np.array([d["py_train_mean_mb"] for d in summary], dtype=float)
    py_pred_mu  = np.array([d["py_pred_mean_mb"] for d in summary], dtype=float)

    # ----------------------------
    # Plot 1: Train time (separate)
    # ----------------------------
    fig, ax = plt.subplots()
    ax.errorbar(N, train_mu, yerr=train_sd, fmt="o-", color=C_TRAIN, capsize=3)
    ax.set_xlabel("Dataset size (N)")
    ax.set_ylabel("Training time (s)")
    ax.set_title("Training time scaling")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "train_time_scaling.png", dpi=150)
    plt.close(fig)

    # ----------------------------
    # Plot 2: Accuracy (separate)
    # ----------------------------
    fig, ax1 = plt.subplots()

    h1 = ax1.errorbar(N, rmse_mu, yerr=rmse_sd, fmt="o-", color=C_RMSE, capsize=3)
    ax1.set_xlabel("Dataset size (N)")
    ax1.set_ylabel("Test RMSE", color=C_RMSE)
    ax1.tick_params(axis="y", colors=C_RMSE)
    ax1.grid(True, which="both", alpha=0.3)

    ax2 = ax1.twinx()
    h2 = ax2.errorbar(N, r2_mu, yerr=r2_sd, fmt="s-", color=C_R2, capsize=3)
    ax2.set_ylabel("Test R²", color=C_R2)
    ax2.tick_params(axis="y", colors=C_R2)

    fig.legend([h1, h2], ["Test RMSE", "Test R²"],
               loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.02))

    ax1.set_title("Accuracy scaling")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outdir / "accuracy_scaling.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------
    # Plot 3: Memory scaling (NO error bars) — tracemalloc
    # ---------------------------------------------------
    x = np.arange(len(N))
    width = 0.38

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.bar(x - width/2, py_train_mu, width, label="Train (Python peak MB)", color=C_MEM_TRAIN)
    ax.bar(x + width/2, py_pred_mu,  width, label="Predict (Python peak MB)", color=C_MEM_PRED)

    ax.set_xlabel("Dataset size (N)")
    ax.set_ylabel("Peak Python allocated memory (MB)")
    ax.set_title("Python memory scaling (tracemalloc peak)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in N], rotation=45, ha="right")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(outdir / "python_memory_scaling.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------
    # Combined subplot (2 rows): time + acc
    # ---------------------------------------
    fig, (ax_t, ax_a) = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True)

    ax_t.errorbar(N, train_mu, yerr=train_sd, fmt="o-", color=C_TRAIN, capsize=3)
    ax_t.set_ylabel("Training time (s)")
    ax_t.set_title("Scaling benchmark")
    ax_t.grid(True, which="both", alpha=0.3)

    h1b = ax_a.errorbar(N, rmse_mu, yerr=rmse_sd, fmt="o-", color=C_RMSE, capsize=3)
    ax_a.set_xlabel("Dataset size (N)")
    ax_a.set_ylabel("Test RMSE", color=C_RMSE)
    ax_a.tick_params(axis="y", colors=C_RMSE)
    ax_a.grid(True, which="both", alpha=0.3)

    ax_r2 = ax_a.twinx()
    h2b = ax_r2.errorbar(N, r2_mu, yerr=r2_sd, fmt="s-", color=C_R2, capsize=3)
    ax_r2.set_ylabel("Test R²", color=C_R2)
    ax_r2.tick_params(axis="y", colors=C_R2)

    fig.legend([h1b, h2b], ["Test RMSE", "Test R²"],
               loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outdir / "scaling_plots_subplot.png", dpi=150)
    plt.close(fig)


def run_benchmark(
    *,
    sizes: List[int],
    repeats: int,
    seed: int,
    quiet: bool,
    outdir: Path,
) -> None:
    _stabilise_threads()
    outdir.mkdir(parents=True, exist_ok=True)

    # Load full dataset once
    X_full, y_full = load_dataset(DATA_PATH)

    cfg = MLPConfig(
        hidden_dims=[64, 32, 16],
        learning_rate=1e-3,
        max_epochs=100,
        batch_size=128,
        weight_decay=0.0,
        device="cpu",
        verbose=False,
    )

    rng = np.random.default_rng(seed)
    results: List[BenchmarkResult] = []

    for rep in range(1, repeats + 1):
        run_sizes = sizes.copy()
        rng.shuffle(run_sizes)  # avoid "first size always pays warm-up"

        for N in run_sizes:
            # deterministic per (rep, N)
            run_seed = seed + 10_000 * rep + N
            res = _run_one(
                N,
                X_full,
                y_full,
                cfg=cfg,
                rep=rep,
                seed=run_seed,
                quiet=quiet,
            )
            results.append(res)

    # Summary + artifacts
    summary = _summarise(results)

    # Always write numeric artifacts first (even if plotting deps are missing)
    _write_csv(outdir / "benchmark_results.csv", results)
    _write_json(
        outdir / "benchmark_results.json",
        {
            "config": {
                "data_path": str(DATA_PATH),
                "sizes": sizes,
                "repeats": repeats,
                "seed": seed,
                "model": {
                    "hidden_dims": [64, 32, 16],
                    "learning_rate": 1e-3,
                    "max_epochs": 100,
                    "batch_size": 128,
                    "device": "cpu",
                },
            },
            "summary": summary,
        },
    )

    # Plotting is optional: skip gracefully if matplotlib is not installed
    try:
        _plot_scaling(summary, outdir)
    except ModuleNotFoundError as e:
        if "matplotlib" in str(e):
            print("\n[plot] matplotlib not installed; skipping plots.")
            print("       Install with: pip install matplotlib")
        else:
            raise


    # Print a clean summary (always)
    print("\n=== Summary (mean ± std over repeats) ===")
    for d in summary:
        N = int(d["n_samples"])
        print(
            f"N={N:5d} | train {d['train_time_mean_s']:.2f}±{d['train_time_std_s']:.2f}s "
            f"| epoch {d['epoch_time_mean_ms']:.1f}±{d['epoch_time_std_ms']:.1f}ms "
            f"| pred {d['pred_time_mean_ms']:.3f}±{d['pred_time_std_ms']:.3f}ms "
            f"| RMSE(test) {d['test_rmse_mean']:.4f}±{d['test_rmse_std']:.4f} "
            f"| R²(test) {d['test_r2_mean']:.4f}±{d['test_r2_std']:.4f}"
        )

    # Print "report subset" for docs (1000/5000/10000)
    report_sizes = {1000, 5000, 10000}
    subset = [d for d in summary if int(d["n_samples"]) in report_sizes]
    if subset:
        print("\n=== Report subset (for documentation) ===")
        for d in subset:
            N = int(d["n_samples"])
            print(
                f"N={N:5d} | train {d['train_time_mean_s']:.2f}±{d['train_time_std_s']:.2f}s "
                f"| epoch {d['epoch_time_mean_ms']:.1f}±{d['epoch_time_std_ms']:.1f}ms "
                f"| pred {d['pred_time_mean_ms']:.3f}±{d['pred_time_std_ms']:.3f}ms "
                f"| test RMSE {d['test_rmse_mean']:.4f}±{d['test_rmse_std']:.4f} "
                f"| R² {d['test_r2_mean']:.4f}±{d['test_r2_std']:.4f}"
            )

    print(f"\nWrote CSV/JSON and plots to: {outdir.resolve()}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline benchmark for 5D regression pipeline.")
    p.add_argument("--min-n", type=int, default=1000, help="Minimum dataset size (inclusive).")
    p.add_argument("--max-n", type=int, default=15000, help="Maximum dataset size (inclusive).")
    p.add_argument("--step", type=int, default=1000, help="Step between dataset sizes.")
    p.add_argument("--repeats", type=int, default=5, help="Repeats per dataset size.")
    p.add_argument("--seed", type=int, default=42, help="Base random seed.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-run printing.")
    p.add_argument(
        "--outdir",
        type=Path,
        default=Path("./performance_outputs"),
        help="Output directory for CSV/JSON/plots (relative to interpolator/backend/).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sizes = list(range(args.min_n, args.max_n + 1, args.step))
    run_benchmark(
        sizes=sizes,
        repeats=args.repeats,
        seed=args.seed,
        quiet=args.quiet,
        outdir=args.outdir,
    )
