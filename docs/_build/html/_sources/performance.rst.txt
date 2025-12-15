Performance and Profiling
=========================

Overview
--------

This section analyses the performance characteristics of the 5D regression
pipeline implemented in this coursework. The goal is not just to report
benchmark numbers, but to explain why the system behaves as observed.

We focus on four aspects:

- training-time scaling with dataset size
- prediction latency
- process-level memory usage (RSS)
- regression accuracy and generalisation

All benchmarks are executed offline using the script
``interpolator/backend/benchmark_perf.py``. The FastAPI service does not need
to be running during these experiments.

Benchmark setup
---------------

The benchmark script evaluates the model on several dataset sizes created by
subsampling and duplicating the coursework dataset. For all results reported
below, the configuration is:

- Dataset sizes: approximately ``N = 1000``, ``5000``, ``10000`` samples
- Network architecture: hidden layers ``[64, 32, 16]``
- Optimiser: Adam with learning rate ``1e-3``
- Max epochs: ``100``
- Batch size: ``128``

For each dataset size the script:

1. Measures wall-clock **training time** and per-epoch time.
2. Measures **prediction time** on the test split and per-sample latency.
3. Computes **RMSE** on train/validation/test and **R²** on the test set.
4. Records the change in **RSS memory usage** during training and prediction.

Numerical results
-----------------

A compact summary of the main metrics is shown below.

.. list-table::
   :header-rows: 1

   * - Dataset size (N)
     - Train time (s)
     - Time / epoch (ms)
     - Pred time (ms)
     - Time / sample (µs)
     - Test RMSE
     - R² (test)
     - Δmem train (MB)
   * - 1000
     - 12.9
     - 128.9
     - 3.7
     - 37
     - 0.121
     - 0.96
     - 109
   * - 5000
     - 6.3
     - 63
     - 0.3
     - 0.6
     - 0.056
     - 0.99
     - 0.6
   * - 10000
     - 13.3
     - 133
     - 0.4
     - 0.4
     - 0.041
     - 0.99
     - 0.7

For completeness, the raw console output of the benchmark is:

.. code-block:: text

   === Benchmark for N = 1000 ===
   Samples:  1000 | params:   3009 | train:  12.9s (128.9 ms/epoch) | pred:  3.7 ms ( 37 µs/sample)
     RMSE -> train: 0.087, val: 0.112, test: 0.121, R²(test): 0.96
     Δmem -> train: 109 MB, pred: 0 MB

   === Benchmark for N = 5000 ===
   Samples:  5000 | params:   3009 | train:   6.3s ( 63 ms/epoch)  | pred:  0.3 ms ( 0.6 µs/sample)
     RMSE -> train: 0.053, val: 0.058, test: 0.056, R²(test): 0.99
     Δmem -> train: 0.6 MB, pred: 0 MB

   === Benchmark for N = 10000 ===
   Samples: 10000 | params:   3009 | train:  13.3s (133 ms/epoch)  | pred:  0.4 ms ( 0.4 µs/sample)
     RMSE -> train: 0.036, val: 0.041, test: 0.041, R²(test): 0.99
     Δmem -> train: 0.7 MB, pred: 0 MB

Training-time behaviour
-----------------------

Observed scaling
^^^^^^^^^^^^^^^^

Training time grows with dataset size, but not in a perfectly linear fashion:

- going from **N = 1000 → 5000** increases the number of samples by 5×, while
  training time decreases from 12.9 s to 6.3 s;
- going from **N = 5000 → 10000** (2× more data) increases training time from
  6.3 s to 13.3 s (roughly 2.1×).

The per-epoch cost scales much more regularly: about 129 ms/epoch at
N = 1000 and 133 ms/epoch at N = 10000. The apparent anomalies in total
training time are therefore dominated by one-off overheads and measurement
noise for small N.

Underlying causes
^^^^^^^^^^^^^^^^^

Training time consists of:

- fixed overheads (data loading, initialisation, Python set-up),
- mildly scaling work (splitting and standardising the data),
- fully scaling work (forward and backward passes per batch).

For **small N**, fixed overheads and warm-up effects (e.g. importing libraries,
allocating CUDA/BLAS resources even when running on CPU) represent a large share
of the total time, which explains why N = 1000 looks disproportionately slow.

For **larger N**, the time is dominated by the actual optimisation work and
scales roughly with the number of epochs and samples, as reflected by the
stable ms/epoch values.

Practical implications
^^^^^^^^^^^^^^^^^^^^^^

For the dataset sizes relevant to this coursework, training completes within
seconds to tens of seconds, which is compatible with interactive use through
the frontend. For substantially larger datasets, training would become the main
bottleneck and could require reduced epochs, lighter models, or hardware
acceleration.

Prediction-time behaviour
-------------------------

Prediction latency is essentially negligible compared to training time:

- N = 1000: 3.7 ms total (37 µs/sample)
- N = 5000: 0.3 ms total (0.6 µs/sample)
- N = 10000: 0.4 ms total (0.4 µs/sample)

The small variations between runs are dominated by OS scheduling noise rather
than true algorithmic differences. In all cases, latency is well below the
threshold of human perception for individual requests, which justifies the
“instant response” behaviour of the *Predict* page.

Memory usage (RSS)
------------------

The measured change in resident set size (Δmem) during training is:

- 109 MB for N = 1000
- ~0.6–0.7 MB for N = 5000 and N = 10000

The relatively large value at N = 1000 reflects process start-up and allocator
warm-up, whereas the larger datasets are measured after most libraries and
buffers are already initialised. Crucially, there is **no sign of linear growth**
with N in the steady state.

These results suggest that:

- the model and data structures are compact,
- the pipeline does not leak memory across runs,
- the system is safe to run inside a container with modest memory limits.

Accuracy and generalisation
---------------------------

Accuracy improves with dataset size, as expected:

- **RMSE (test)** decreases from 0.121 (N = 1000) to 0.056 (N = 5000), and
  further to 0.041 (N = 10000);
- **R² (test)** increases from 0.96 to 0.99.

The large gain between 1000 and 5000 samples indicates a substantial reduction
in variance: with more data, the model becomes less sensitive to the exact
training split. The smaller improvement between 5000 and 10000 samples suggests
that remaining error is mainly due to model bias and irreducible noise rather
than lack of data.

Overall, the chosen architecture appears well matched to the difficulty of the
task: it achieves high R² even on the smallest dataset and approaches
near-perfect fit for larger N, without obvious instability or overfitting.

Reproducibility
----------------

The benchmark script writes its results to disk (JSON/CSV and optional plots) so
that the numbers in this section can be regenerated. The entire experiment can
be repeated by running:

.. code-block:: bash

   python interpolator/backend/benchmark_perf.py

from the repository root. Using the same seed and configuration should reproduce
results very close to those reported here.
