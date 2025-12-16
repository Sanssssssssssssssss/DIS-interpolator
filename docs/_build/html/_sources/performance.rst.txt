Performance and Profiling
=========================

Purpose and scope
-----------------

This section analyses the performance characteristics of the 5D regression
pipeline implemented in this coursework. Rather than merely reporting benchmark
numbers, the goal is to understand **how and why** the system behaves as
observed, and what this implies for practical use.

The analysis focuses on four questions:

- how training time scales with dataset size,
- whether prediction latency supports interactive usage,
- how process-level memory usage behaves as data size increases,
- how regression accuracy and generalisation improve with more data.

All benchmarks are executed **offline** using
``interpolator/backend/benchmark_perf.py``. The FastAPI service and frontend are
not running during these experiments.

Experimental methodology
------------------------

Metrics
^^^^^^^

The following metrics are recorded:

- **Training time**: wall-clock time for the full training run and average
  time per epoch.
- **Prediction latency**: wall-clock time to predict on the test split and
  average per-sample latency.
- **Memory usage**: change in resident set size (RSS) at the process level.
- **Accuracy**: RMSE and R² evaluated on the test split.

All timing measurements use ``time.perf_counter``. Results are reported as
**mean ± standard deviation** over repeated runs.

Experimental design
^^^^^^^^^^^^^^^^^^^

A sweep over dataset size is performed from **N = 1000** to **N = 15000** in
steps of 1000. Larger datasets are constructed by subsampling and duplicating
the original coursework dataset using a fixed random seed.

The model configuration is fixed throughout:

- network architecture: hidden layers ``[64, 32, 16]``,
- optimiser: Adam with learning rate ``1e-3``,
- batch size: ``128``,
- maximum epochs: ``100``,
- device: CPU.

Each dataset size is benchmarked over 5 repeats. For clarity in the main text,
results for ``N = 1000, 5000, 10000`` are highlighted, while the full sweep is
used to generate scaling plots.

Results
-------

Training-time scaling
^^^^^^^^^^^^^^^^^^^^^

.. figure:: _static/train_time_scaling.png
   :width: 80%
   :alt: Training time scaling with dataset size

Training time increases approximately linearly with dataset size across the
full sweep. When normalised by the number of epochs, the time per epoch also
grows smoothly with N, indicating that the dominant cost scales with the number
of samples processed per epoch.

A compact numerical summary for representative dataset sizes is shown below.

.. list-table::
   :header-rows: 1

   * - Dataset size (N)
     - Train time (s)
     - Time / epoch (ms)
     - Prediction time (ms)
     - Test RMSE
     - R² (test)
   * - 1000
     - 0.63 ± 0.02
     - 6.3 ± 0.2
     - 0.38 ± 0.01
     - 0.136 ± 0.022
     - 0.93 ± 0.03
   * - 5000
     - 2.92 ± 0.07
     - 29.2 ± 0.7
     - 0.45 ± 0.01
     - 0.055 ± 0.007
     - 0.989 ± 0.003
   * - 10000
     - 5.78 ± 0.12
     - 57.8 ± 1.2
     - 0.57 ± 0.06
     - 0.037 ± 0.005
     - 0.995 ± 0.001

Prediction latency
^^^^^^^^^^^^^^^^^^

Prediction latency is consistently sub-millisecond across all tested dataset
sizes. Small fluctuations between runs are dominated by OS scheduling noise
rather than algorithmic effects.

This behaviour is expected: inference consists of a forward pass through the
trained network, whose cost depends on model size and batch size rather than
the size of the training dataset. These results support interactive use of the
*Predict* page in the frontend.

Accuracy scaling and generalisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: _static/accuracy_scaling.png
   :width: 80%
   :alt: Accuracy scaling with dataset size

Test RMSE decreases rapidly as dataset size increases and then gradually
saturates, while test R² approaches 1 for larger N. This trend is consistent
across repeated runs.

The sharp improvements at small N reflect variance reduction as more data
become available. At larger dataset sizes, remaining error is increasingly
dominated by model bias and irreducible noise, leading to diminishing returns.

Interpretation
--------------

Training-time behaviour
^^^^^^^^^^^^^^^^^^^^^^^

The near-linear scaling of training time with dataset size follows directly
from the fixed model architecture and batch size: each training epoch processes
O(N) samples, and the cost of forward and backward passes dominates for larger
datasets.

Minor deviations from perfect linearity are attributable to Python overhead,
BLAS scheduling, and cache effects, but these are small relative to the overall
trend.

Memory usage
^^^^^^^^^^^^

The measured change in RSS during training remains small and does not grow
linearly with dataset size. This suggests that memory usage is dominated by
fixed allocations rather than data-dependent growth, and no evidence of memory
leakage is observed.

Practical implications
^^^^^^^^^^^^^^^^^^^^^^

For the dataset sizes relevant to this coursework, training completes within a
few seconds, while inference latency is effectively instantaneous. The system
therefore supports interactive use while benefiting from improved accuracy as
more data become available.

Limitations
-----------

Several factors should be considered when interpreting these results:

- timing measurements are subject to OS scheduling and numerical library
  behaviour on shared CPU resources,
- larger datasets are constructed by duplicating samples, which does not fully
  replicate the statistical properties of genuinely new data,
- RSS-based memory measurements do not capture short-lived peak allocations.

Despite these limitations, the observed trends are consistent and robust across
repeated runs.

Reproducibility
---------------

All results in this section can be reproduced by rerunning the benchmark script.
The full sweep used to generate the scaling plots can be executed as:

.. code-block:: bash

   python interpolator/backend/benchmark_perf.py \
       --quiet --repeats 5 --min-n 1000 --max-n 15000 --step 1000

The script writes machine-readable artifacts (CSV/JSON) and plots to disk, so
that the reported tables and figures can be regenerated consistently.
