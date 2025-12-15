Quickstart
==========

Local with Docker (recommended)
-------------------------------


From the repository root (``cx272/``), you can launch the entire stack using:

.. code-block:: bash

   ./run_stack.sh

or directly via Docker:

.. code-block:: bash

   docker compose up --build

This will start:

* the **backend** on http://localhost:8000
* the **frontend** on http://localhost:3000

Then you can:

1. Open the frontend at http://localhost:3000
2. Upload ``coursework_dataset.pkl`` on the ``/upload`` page
3. Train a model on ``/train``
4. Make predictions on ``/predict``

Stop everything with::

   docker compose down

To build the documentation:

.. code-block:: bash

   ./build_docs.sh


Local without Docker
--------------------

1. Start backend::

      cd interpolator/backend
      python -m venv .venv
      source .venv/bin/activate
      pip install -e .
      uvicorn backend.main:app --host 0.0.0.0 --port 8000

2. Start frontend in another terminal::

      cd interpolator/frontend
      npm install
      npm run dev

Again, open http://localhost:3000 in your browser.
