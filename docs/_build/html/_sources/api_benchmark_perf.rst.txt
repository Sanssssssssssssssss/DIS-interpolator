backend.benchmark_perf
======================

Offline benchmark script for the 5D regression pipeline.

This module is intended to be run as a script, for example:

.. code-block:: bash

   cd interpolator/backend
   python benchmark_perf.py

It constructs datasets of different sizes from the coursework data, trains the
MLP regressor and records timing, memory and accuracy metrics. The results are
written to disk for later analysis in the documentation.

Detailed API
------------

.. automodule:: backend.benchmark_perf
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:
