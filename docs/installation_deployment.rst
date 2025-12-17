Installation and Deployment
===========================

This section describes the required environment, the project layout, how to
build the documentation locally, and how to launch the full system using the
provided helper scripts. The recommended workflow is to use Docker, which
provides a consistent runtime environment across machines.

Prerequisites
-------------

To run the system, you will need:

* **Docker** and **docker compose v2** (recommended and required for full stack)
* **Python 3.12** (only required for local backend development or documentation build)
* **Node.js 20+** (only required for local frontend development)

Running the system does **not** require installing Python or Node.js if Docker
is used.

Project layout and root directory
---------------------------------

The repository root for this coursework is::

    cx272/

All Docker commands and helper scripts must be executed from this directory.

A simplified directory tree:

::

    cx272/
    ├── build_docs.sh          # build Sphinx documentation
    ├── run_stack.sh           # launch backend + frontend via docker compose
    ├── docker-compose.yml
    ├── docs/                  # Sphinx documentation (source + build)
    │   ├── conf.py
    │   ├── index.rst
    │   ├── user_guide.rst
    │   ├── installation_deployment.rst
    │   ├── api_reference.rst
    │   └── _static/
    └── interpolator/
        ├── backend/           # FastAPI application
        ├── frontend/          # Next.js UI
        └── data/              # dataset folder (if used)

Building the documentation
--------------------------

The documentation is located in ``cx272/docs`` and can be built using the
provided script:

.. code-block:: bash

   ./build_docs.sh

This generates HTML output in:

::

    cx272/docs/_build/html/index.html

Open this file directly in your browser using a ``file://`` URL, as required by
the coursework specification.

Docker-based deployment (recommended)
-------------------------------------

To launch the complete technology stack (backend + frontend), run:

.. code-block:: bash

   ./run_stack.sh

This script:

1. Executes ``docker compose up --build`` from the project root
2. Starts the backend at ``http://localhost:8000``
3. Starts the frontend at ``http://localhost:3000``
4. Optionally opens the frontend automatically in your browser

Once running, you can access:

* **Frontend UI:** http://localhost:3000  
* **Backend API documentation:** http://localhost:8000/docs  

To stop all services:

.. code-block:: bash

   docker compose down

Local development (without Docker, optional)
--------------------------------------------

This workflow is optional and intended only for debugging or development.

Backend:

.. code-block:: bash

   cd interpolator/backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   uvicorn backend.main:app --host 0.0.0.0 --port 8000

Frontend:

.. code-block:: bash

   cd interpolator/frontend
   npm install
   npm run dev

The frontend will be available at ``http://localhost:3000``.

Troubleshooting
---------------

**Port already in use**  

Terminate previous containers or adjust ports in ``docker-compose.yml``.

**docker compose: command not found**  

Install Docker Desktop (Windows/Mac) or install the docker-compose-plugin on Linux.

**Documentation build fails**  

Ensure Sphinx is installed using:  
``pip install -r requirements.txt``  
Also verify that the ``docs/_static`` directory exists if images are used.

