Tests
=====

The backend ships with a small but comprehensive pytest suite under
``interpolator/backend/tests``. The tests are designed to cover the complete
regression pipeline, from raw data loading to model training and the public
FastAPI endpoints.

Test structure
--------------

* ``test_data.py`` - behaviour of :mod:`fivedreg.data`

  * generates small synthetic datasets on disk in a temporary directory
  * tests loading a valid ``.pkl`` dataset via :func:`load_dataset`
  * validates input shapes and raises clear errors when keys or dimensions
    are incorrect
  * verifies that :func:`split_and_standardize` produces consistent
    train/validation/test splits
  * checks that the standardised training features have mean ≈ 0 and variance
    ≈ 1 in each dimension
  * ensures invalid split sizes (e.g. ``val_size + test_size >= 1``) cause
    a :class:`ValueError`

* ``test_model.py`` - behaviour of :mod:`fivedreg.model`

  * constructs :class:`MLPConfig` and :class:`MLPRegressor` on a simple
    synthetic linear regression task
  * runs a short training loop and verifies that the loss decreases over
    epochs (last loss < first loss)
  * checks that :meth:`MLPRegressor.predict` returns outputs with the correct
    shape
  * ensures that calling ``predict`` before ``fit`` raises a
    :class:`RuntimeError`, so models cannot be used in an uninitialised state

* ``test_api.py`` - FastAPI integration tests for :mod:`backend.main`

  * constructs a :class:`fastapi.testclient.TestClient` around the FastAPI app
  * exercises the ``GET /health`` endpoint and checks that the JSON payload
    reports overall status and the ``has_dataset`` / ``has_model`` flags
  * runs a full in-memory workflow through the HTTP API:

    1. **Upload** - creates a small synthetic dataset in ``.pkl`` format and
       uploads it via ``POST /upload``; verifies status, number of samples,
       and feature dimension.
    2. **Train** - triggers model training with a small number of epochs via
       ``POST /train``; checks that the backend reports training status,
       sample counts, and RMSE values.
    3. **Predict** - sends one or more 5D input vectors to ``POST /predict``
       and asserts that the response contains the expected number of
       predictions.

Together, these tests provide both unit-level coverage (data and model logic)
and end-to-end coverage (upload → train → predict via the API).

Running the tests
-----------------

The tests are intended to run from the backend directory in a local Python
environment.

From ``interpolator/backend``:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate
   pip install -e .[tests]   # or: pip install -e . pytest httpx
   python -m pytest -s tests

All datasets used in the tests are generated on the fly and kept small, so the
suite should complete quickly on a typical development machine. A fully passing
run indicates that the core data loading, model training, and API workflow are
functioning as expected.
