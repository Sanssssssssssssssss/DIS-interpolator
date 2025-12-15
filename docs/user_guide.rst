User Guide
==========

This guide explains how to use the C1 Interpolator system from a user-facing
perspective. It describes the overall workflow and documents the four main
frontend pages: *Home*, *Upload*, *Train*, and *Predict*. The numbered labels
in each screenshot correspond to the elements described in the lists below.

Overall workflow
----------------

The typical workflow is:

1. Start the backend and frontend (see :doc:`installation_deployment`).
2. Open the web UI at ``http://localhost:3000``.
3. Upload the 5D dataset.
4. Configure hyperparameters and train the model.
5. Make predictions using the trained model.

Home page
---------

.. figure:: _static/home_page.png
   :width: 90%
   :alt: Home page with annotated UI elements

   Home page with navigation bar, status indicators, and workflow cards.

The *Home* page provides an overview of the tool and the current system state.

1. **Top navigation bar (Home, Upload, Train, Predict)**  
   Global navigation that allows the user to jump directly to any of the
   three workflow pages. The *Home* tab shows the overview; the other tabs
   are shortcuts to the corresponding steps.

2. **Status indicators (Status, Dataset uploaded, Model trained)**  
   Small status chips driven by the backend ``GET /health`` endpoint. They show:
   - whether the backend is reachable (*Status: ok*),
   - whether a dataset has been uploaded,
   - whether a model has been successfully trained.  

   These indicators give an at-a-glance view of whether the system is ready
   for training or prediction and are updated automatically based on the
   backend health response.

3. **Workflow cards (Upload dataset / Train model / Make predictions)**  
   Three cards summarise the end-to-end pipeline:
   - *Upload dataset*: first step, load the 5D dataset.
   - *Train model*: second step, configure and train the MLP.
   - *Make predictions*: final step, run inference on new 5D inputs.  
   Each card contains a short description and a link to the relevant page.

Upload page
-----------

.. figure:: _static/upload_page.png
   :width: 90%
   :alt: Upload page with annotated UI elements

   Upload page showing the step indicator and dataset upload form.

The *Upload* page is used to load the regression dataset into the backend.

1. **Step indicator (Upload → Train → Predict)**  
   A progress bar showing that the current step is *Upload*. Later steps
   (*Train* and *Predict*) are shown but inactive until the dataset is loaded.

2. **Dataset file selector**  
   File input control for choosing the dataset file. The backend accepts the
   coursework ``.pkl`` file and also ``.npz`` with the same keys for
   robustness.

3. **Upload button**  
   Submits the selected file to the backend. On success, the dataset is stored,
   basic validation is performed, and the global status updates to
   **Dataset uploaded: Yes**. On failure, a clear error message is displayed
   and the workflow does not proceed.

Train page
----------

.. figure:: _static/train_page.png
   :width: 90%
   :alt: Train page with annotated UI elements

   Train page for configuring hyperparameters and launching training.

The *Train* page configures and runs the model-training pipeline.

1. **Hyperparameter form**  
   Input fields for the main training configuration:
   - *Hidden layer sizes*: comma-separated list of integers (e.g. ``64,32,16``).
   - *Learning rate*: optimizer step size (e.g. ``0.001``).
   - *Max epochs*: maximum number of training epochs.
   - *Batch size*: mini-batch size for each optimizer step.
   - *Weight decay*: L2 regularisation strength.  
   These settings are sent to the backend as part of the training request.

2. **Start training button**  
   Launches training on the uploaded dataset using the chosen hyperparameters.
   While training, the backend reports the train/validation split sizes and
   RMSE values. After a successful run, the global status updates to
   **Model trained: Yes**, enabling the *Predict* step.

Predict page
------------

.. figure:: _static/predict_page.png
   :width: 90%
   :alt: Predict page with annotated UI elements

   Predict page for interactive inference with the trained model.

The *Predict* page provides an interface for running predictions with the
trained model.

1. **Input vector row (x1–x5)**  
   A row of five input fields representing a single 5D feature vector
   ``(x₁, x₂, x₃, x₄, x₅)``. Each row corresponds to one prediction. The
   user can edit the values directly before running inference.

2. **“Add another vector” button**  
   Adds an additional input row, allowing multiple 5D vectors to be submitted
   in a single request. The backend returns one prediction per row.

3. **“Run prediction” button**  
   Sends all currently visible input vectors to the backend and displays the
   predicted target values returned by the model.

4. **“Back to training” button**  
   Navigates back to the *Train* page, making it easy to adjust
   hyperparameters, retrain the model, and iteratively improve performance.

5. **“Back to home” button**  
   Returns to the *Home* page, where the user can see the updated status and
   restart the workflow if needed.

If the user opens the *Predict* page before uploading a dataset or training a
model, the interface displays a warning and disables prediction until the
previous steps are completed.

Practical usage example
-----------------------

A complete example workflow:

1. Start the system using ``./run_stack.sh``.
2. On the *Home* page, verify that the backend status is *ok*.
3. Go to the *Upload* page and load ``coursework_dataset.pkl``.
4. Move to the *Train* page and use the default hyperparameters to train a model.
5. Open the *Predict* page, enter a 5D input vector, and click *Run prediction*.
6. Optionally adjust hyperparameters and repeat training to explore different
   model configurations.

Further reading
---------------

* Backend endpoints and Python APIs are documented in :doc:`api_reference`.
* Automated tests for the full workflow are described in :doc:`tests`.
