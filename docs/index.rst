.. cx272 C1 Interpolator documentation master file, created by
   sphinx-quickstart on Wed Dec 10 03:56:46 2025.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

cx272 C1 Interpolator documentation
===================================

.. figure:: _static/example_page.png
   :width: 90%
   :alt: Upload page with annotated UI elements

   Home page of the C1 Interpolator web interface.

This site documents an end-to-end implementation of the CX272 C1 5D regression
coursework for the Data Intensive Science MPhil programme. The project turns a
five-dimensional regression problem into a small, self-contained data product
with training code, an HTTP API, a web frontend, and a containerised deployment.

At a high level, the system provides:

* A reusable Python package :mod:`fivedreg` for dataset loading, preprocessing,
  and model training.
* A FastAPI backend exposing endpoints for training regression models and
  serving predictions.
* A Next.js frontend that allows users to upload the coursework dataset,
  configure a training run, and interactively query the trained model.
* A pytest-based test suite and a Docker / docker-compose setup that runs the
  entire stack locally with minimal manual configuration.

The repository is organised so that a new user can:

1. Build this documentation locally and browse it via ``file://`` URLs.
2. Start the backend and frontend together using Docker and a small helper
   script.
3. Upload the provided dataset, train a model, and inspect predictions through
   the web interface or directly via the API.

.. note::

   For a very short “how do I run this?” summary, see :doc:`quickstart`.

Contents
--------

.. toctree::
   :maxdepth: 2

   quickstart
   installation_deployment
   user_guide
   tests
   performance
   api_reference
