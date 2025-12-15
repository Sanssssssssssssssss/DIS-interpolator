API reference
=============

This section documents the main Python modules that make up the C1 Interpolator
backend. Each entry links to a page with API documentation generated from the
source docstrings.

Core backend modules
--------------------

.. list-table::
   :header-rows: 1

   * - Module
     - Description
   * - :mod:`backend.main`
     - FastAPI application and orchestration helpers for the 5D regression
       pipeline (dataset upload, training and prediction entry points).
   * - :mod:`fivedreg.data`
     - Data loading, validation, splitting, and standardisation utilities.
   * - :mod:`fivedreg.model`
     - Neural-network regressor and configuration classes for the 5D task.
   * - :mod:`backend.benchmark_perf`
     - Offline benchmarking script for training time, prediction latency,
       memory usage, and accuracy.

Detailed module documentation
-----------------------------

.. toctree::
   :maxdepth: 1

   api_backend_main
   api_fivedreg_data
   api_fivedreg_model
   api_benchmark_perf


For further functions and information, click the name in the table to jump to the details page.
