Tests
=====

The backend includes a pytest suite under ``interpolator/backend/tests``.
The tests cover both **unit-level logic** (data handling and the model API)
and an **end-to-end FastAPI workflow** (upload → train → predict).

A key design choice is that the FastAPI backend maintains a small global
in-memory state (dataset, splits, model). The test suite therefore resets
this state between tests to ensure isolation and reproducibility.

Test structure
--------------

* ``test_data.py`` — behaviour of :mod:`fivedreg.data`

  * creates small synthetic datasets and serialises them to ``.pkl`` for testing
  * validates that :func:`load_dataset` accepts multiple dataset containers:

    - dicts with ``{"X","y"}``
    - dicts with ``{"data","target"}``
    - 2-tuples / 2-lists ``(X, y)``

  * checks shape validation and error handling:

    - file-not-found handling
    - incorrect keys
    - non-2D feature arrays
    - wrong feature dimension (must be 5)
    - mismatched sample counts between ``X`` and ``y``

  * verifies missing-value handling:

    - NaN imputation for feature columns
    - NaN imputation for targets

  * verifies that :func:`split_and_standardize`:

    - returns consistent train/val/test shapes
    - standardises *training* features to mean ≈ 0 and std ≈ 1 per dimension
    - rejects invalid split fractions (e.g. ``val_size + test_size >= 1``)
    - is deterministic given the same ``random_state``

* ``test_model.py`` — behaviour of :mod:`fivedreg.model`

  * trains :class:`MLPRegressor` on a small synthetic regression task
  * verifies a sklearn-like interface:

    - :meth:`MLPRegressor.fit` returns a per-epoch loss history
    - :meth:`MLPRegressor.predict` returns outputs with the correct shape

  * checks important safety and edge cases:

    - calling ``predict`` before ``fit`` raises :class:`RuntimeError`
    - training updates parameters (weights change after optimisation)
    - both NumPy arrays and torch tensors are accepted as inputs
    - optional overrides (e.g. ``epochs=...``) behave as expected
    - boundary cases such as very large batch sizes still run correctly

* ``test_api.py`` — FastAPI integration tests for :mod:`backend.main`

  * uses :class:`fastapi.testclient.TestClient` to test the HTTP interface
  * checks ``GET /health`` and validates the ``has_dataset`` / ``has_model`` flags
  * tests a full API workflow:

    1. **Upload**: accepts both ``.pkl`` (preferred) and ``.npz`` (compatibility),
       and validates response metadata.
    2. **Train**: starts training via ``POST /train`` and checks RMSE fields and
       dataset split counts.
    3. **Predict**: calls ``POST /predict`` and verifies output length and
       finite numeric predictions.

  * tests error paths for robustness:

    - training without uploading a dataset (HTTP 400)
    - prediction before training (HTTP 400)
    - invalid file extensions / invalid shapes / invalid keys (HTTP 400)
    - invalid request payloads rejected by validation (HTTP 422)
    - invalid prediction input shapes (HTTP 400 / 422)

Because several tests are parameterised (e.g. multiple file formats and input
failure cases), the suite contains more than a handful of test items even
though it is organised into only a few files.

Running the tests
-----------------

Run from the backend directory:

.. code-block:: bash

   cd interpolator/backend
   source .venv/bin/activate
   python -m pytest -q

To see print output / logs:

.. code-block:: bash

   python -m pytest -s

Coverage
--------

To measure coverage for the core code (recommended targets):

.. code-block:: bash

   python -m pip install pytest-cov
   python -m pytest -q --cov=fivedreg --cov=backend.main --cov-report=term-missing

.. note::

   Coverage is intentionally reported for the *library and backend code* (e.g. ``fivedreg`` and ``backend.main``)
   and excludes standalone benchmarking scripts such as ``benchmark_perf.py``, since benchmarks are not executed
   as part of the pytest suite and would otherwise artificially reduce the reported coverage.


To generate a browsable HTML coverage report:

.. code-block:: bash

   python -m pytest -q --cov=fivedreg --cov=backend.main --cov-report=html
   xdg-open htmlcov/index.html
