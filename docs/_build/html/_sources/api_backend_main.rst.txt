backend.main
============

FastAPI backend for the 5D regression coursework.

This module defines the FastAPI application and the HTTP endpoints used by the
frontend. It also keeps track of the current dataset, data splits and trained
model in memory.

Classes
-------

.. list-table::
   :header-rows: 1

   * - Class
     - Description
   * - :class:`AppState`
     - Holds the current dataset ``X, y``, the :class:`~fivedreg.data.DataSplits`
       object and the trained :class:`~fivedreg.model.MLPRegressor` instance.
   * - :class:`TrainRequest`
     - Pydantic model describing the hyper-parameters for training the MLP
       (hidden dimensions, learning rate, batch size, etc.).
   * - :class:`TrainResponse`
     - Response schema summarising a completed training run (numbers of
       samples, train/validation RMSE, and the config used).
   * - :class:`PredictRequest`
     - Pydantic model for the ``/predict`` endpoint containing one or more 5D
       input vectors.
   * - :class:`PredictResponse`
     - Response schema returning the model predictions and a status flag.

Endpoints
---------

.. list-table::
   :header-rows: 1

   * - Function
     - Description
   * - :func:`health`
     - Health-check endpoint returning the service status and whether a
       dataset and trained model are available.
   * - :func:`upload_dataset`
     - Upload a 5D regression dataset file (``.pkl`` or ``.npz``), validate
       its structure and store it on the backend.
   * - :func:`train`
     - Train an MLP regression model on the uploaded dataset using the
       hyper-parameters provided in :class:`TrainRequest`.
   * - :func:`predict`
     - Generate predictions for one or more new 5D input vectors and return
       them in a :class:`PredictResponse`.

Detailed API
------------

.. automodule:: backend.main
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:
