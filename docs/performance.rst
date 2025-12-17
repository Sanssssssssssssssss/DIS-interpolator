Performance and Profiling
=========================

Purpose and scope
-----------------

This section analyses the performance characteristics of the 5D regression
pipeline implemented in this coursework. 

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
- **Memory usage**: peak Python allocations via ``tracemalloc`` (MB), with RSS used
  only as a coarse process-level reference.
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
full sweep. With the number of epochs fixed, the mean time per epoch grows
smoothly with N, indicating that the dominant cost is proportional to the
number of samples processed per epoch (rather than one-off overheads). 
For a fixed epoch count :math:`E` and batch size :math:`B`, each epoch
processes approximately :math:`N/B` mini-batches. The total training cost is
therefore :math:`O(E\,N)` (linear in :math:`N` (i.e. `O(N)` ) for fixed :math:`E`).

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
     - 1.54 ± 0.10
     - 15.4 ± 1.0
     - 1.596 ± 0.257
     - 0.1414 ± 0.0135
     - 0.9209 ± 0.0225
   * - 5000
     - 7.76 ± 0.36
     - 77.6 ± 3.6
     - 1.635 ± 0.177
     - 0.0591 ± 0.0047
     - 0.9869 ± 0.0025
   * - 10000
     - 15.54 ± 0.83
     - 155.4 ± 8.3
     - 1.796 ± 0.464
     - 0.0398 ± 0.0047
     - 0.9943 ± 0.0013


Prediction latency
^^^^^^^^^^^^^^^^^^

Prediction latency remains in the low millisecond range (typically around
1.6--2.5 ms) across all tested dataset sizes. The small fluctuations between
runs are dominated by OS scheduling noise and Python/BLAS overhead rather than
algorithmic effects.

This behaviour is expected, inference consists of a forward pass through a
fixed-size network, so its cost depends primarily on model size and the number
of queried samples, not on the size of the training dataset. In practice, this
latency is low enough to support interactive use of the frontend *Predict* page.


Memory usage scaling
^^^^^^^^^^^^^^^^^^^^

.. figure:: _static/python_memory_scaling.png
   :width: 85%
   :alt: Python memory scaling (tracemalloc peak) with dataset size

To make memory trends easier to interpret, the peak Python-level is reported
allocations measured by ``tracemalloc`` during training and prediction. The
measured Python peak increases gradually with dataset size during training,
while remaining nearly constant during prediction.

The monotonic growth in training reflects larger temporary arrays and
bookkeeping associated with handling more samples, whereas prediction performs
a relatively small amount of work per call and therefore shows a constant
Python allocation footprint across N.

.. figure:: _static/pred_tracemalloc_bars.png
   :width: 85%
   :alt: Prediction Python memory usage (tracemalloc peak) vs batch size for a fixed trained model

To further probe the prediction phase, the trained model is fixed in 5000 training samples, 
and vary the prediction batch size :math:`N`. In this setting, the ``tracemalloc`` peak
increases approximately linearly with :math:`N`, consistent with
Python-side allocations for constructing the scaled batch and materialising the
output arrays. The absolute footprint remains small (sub-MB), indicating that
prediction is lightweight at the Python level even when batch size grows.


Accuracy scaling and generalisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: _static/accuracy_scaling.png
   :width: 80%
   :alt: Accuracy scaling with dataset size

Test RMSE decreases rapidly as dataset size increases and then gradually
saturates, while test R² approaches 1 for larger N. The most pronounced gains
occur in the low-data regime (up to a few thousand samples), after
improvements become incremental, consistent with returns from
additional (and increasingly redundant) training data.


Interpretation
--------------


Training-time behaviour
^^^^^^^^^^^^^^^^^^^^^^^

The near-linear scaling of training time with dataset size follows directly
from the fixed model architecture, batch size, and epoch count: each epoch
processes **O(N)** samples, and the forward with backward passes dominate computation
once initialisation overheads are diminished.

Minor deviations from perfect linearity are expected in practice due to cache
effects, Python overhead, and numerical library scheduling, but these do not
change the overall scaling trend.


Memory usage
^^^^^^^^^^^^

The peak Python allocation reported by ``tracemalloc`` grows smoothly with
dataset size during training. This indicates that the training pipeline has
no abrupt memory spikes and that memory growth is gradual and predictable over
the tested range of ``N``.

In contrast, the peak Python allocation during prediction remains almost
constant across dataset sizes, which inference is a forward pass
through a fixed size network and does not need to store training state for 
every samples. Overall, these results suggest that memory behaviour is stable for both
training and interactive inference under the current configuration. 
Within the tested range of :math:`N`, we do not observe a clear Python-level
memory bottleneck, although larger-scale runs could still expose higher memory
pressure as intermediate arrays and framework overheads grow.


Practical implications
^^^^^^^^^^^^^^^^^^^^^^

For dataset sizes relevant to this coursework, training remains comfortably
within tens of seconds on CPU, while inference latency stays in the
low-millisecond range. The system therefore supports interactive usage, and the
main trade-off is between training time and the diminishing accuracy gains
observed at larger N.

Limitations
-----------

Several factors should be considered when interpreting these results:

- timing measurements are subject to OS scheduling and numerical library
  behaviour on shared CPU resources,
- larger datasets are constructed by duplicating samples, which does not fully
  replicate the statistical properties of genuinely new data,
- ``tracemalloc`` measures Python allocations only and does not capture native
  memory usage inside NumPy/PyTorch, so it should be interpreted as a proxy for
  Python-level allocation behaviour rather than total process memory.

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


Appendix: Full benchmark table
------------------------------

The table below reports the full sweep (mean ± std over 5 repeats) used to
generate the scaling plots.

.. list-table::
   :header-rows: 1

   * - N
     - Train time (s)
     - Time / epoch (ms)
     - Pred time (ms)
     - Test RMSE
     - Test R²
   * - 1000
     - 1.54 ± 0.10
     - 15.4 ± 1.0
     - 1.596 ± 0.257
     - 0.1414 ± 0.0135
     - 0.9209 ± 0.0225
   * - 2000
     - 3.10 ± 0.03
     - 31.0 ± 0.3
     - 1.791 ± 0.347
     - 0.0950 ± 0.0135
     - 0.9672 ± 0.0081
   * - 3000
     - 4.57 ± 0.22
     - 45.7 ± 2.2
     - 1.672 ± 0.217
     - 0.0805 ± 0.0118
     - 0.9763 ± 0.0078
   * - 4000
     - 5.85 ± 0.17
     - 58.5 ± 1.7
     - 2.012 ± 0.617
     - 0.0625 ± 0.0111
     - 0.9853 ± 0.0049
   * - 5000
     - 7.76 ± 0.36
     - 77.6 ± 3.6
     - 1.635 ± 0.177
     - 0.0591 ± 0.0047
     - 0.9869 ± 0.0025
   * - 6000
     - 9.25 ± 0.30
     - 92.5 ± 3.0
     - 2.014 ± 0.281
     - 0.0544 ± 0.0059
     - 0.9892 ± 0.0021
   * - 7000
     - 10.43 ± 0.75
     - 104.3 ± 7.5
     - 2.551 ± 0.642
     - 0.0461 ± 0.0019
     - 0.9923 ± 0.0007
   * - 8000
     - 12.06 ± 0.78
     - 120.6 ± 7.8
     - 1.967 ± 0.434
     - 0.0438 ± 0.0048
     - 0.9931 ± 0.0015
   * - 9000
     - 14.00 ± 0.53
     - 140.0 ± 5.3
     - 2.144 ± 0.445
     - 0.0399 ± 0.0073
     - 0.9942 ± 0.0019
   * - 10000
     - 15.54 ± 0.83
     - 155.4 ± 8.3
     - 1.796 ± 0.464
     - 0.0398 ± 0.0047
     - 0.9943 ± 0.0013
   * - 11000
     - 16.77 ± 0.72
     - 167.7 ± 7.2
     - 1.843 ± 0.505
     - 0.0401 ± 0.0033
     - 0.9943 ± 0.0010
   * - 12000
     - 17.95 ± 0.54
     - 179.5 ± 5.4
     - 1.984 ± 0.421
     - 0.0356 ± 0.0016
     - 0.9954 ± 0.0003
   * - 13000
     - 19.44 ± 0.42
     - 194.4 ± 4.2
     - 1.971 ± 0.622
     - 0.0352 ± 0.0057
     - 0.9955 ± 0.0016
   * - 14000
     - 21.14 ± 0.47
     - 211.4 ± 4.7
     - 2.116 ± 0.487
     - 0.0348 ± 0.0013
     - 0.9956 ± 0.0003
   * - 15000
     - 22.42 ± 0.61
     - 224.2 ± 6.1
     - 1.611 ± 0.179
     - 0.0309 ± 0.0035
     - 0.9965 ± 0.0009
