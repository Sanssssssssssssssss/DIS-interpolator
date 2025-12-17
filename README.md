# CX272 Interpolator Coursework

This repository implements a small 5-D regression system with:

- a **FastAPI backend** (in `interpolator/backend`)
- a **Next.js frontend** (in `interpolator/frontend`)
- a reusable **Python package** (`fivedreg`) for data loading, training, and inference
- a **pytest test suite** (in `interpolator/backend/tests`)
- **Sphinx documentation** (in `docs/`, locally buildable HTML)
- a **benchmarking / profiling script** (in `interpolator/backend/benchmark_perf.py`)
- root-level **helper scripts** for starting the full stack and building docs
- a **Docker / Docker Compose** setup to run everything reproducibly

## Quick start (TL;DR)

Open Docker Desktop, from the repository root `cx272`:

1. Make the helper scripts executable (first time only):

   ```bash
   chmod +x ./run_stack.sh ./build_docs.sh
   ```

2. Start the full stack (backend + frontend) with Docker:

   ```bash
   bash ./run_stack.sh
   ```

3. Build the HTML documentation locally:

   ```bash
   bash ./build_docs.sh
   ```

Then (the script will try to open these automatically after build):

* **Frontend UI (Docker):** `http://localhost:3000`
  If it doesn’t open automatically, paste the URL into your browser.

* **Documentation (local file):** `docs/_build/html/index.html`
  If it doesn’t open automatically, open the file manually (double-click), or paste this into your browser address bar:
  `file:///ABSOLUTE/PATH/TO/docs/_build/html/index.html`

* **Backend API docs (Swagger, Docker):** `http://localhost:8000/docs`


---

## 1. Requirements

- Python 3.12 (for building docs / running local backend tests)
- Node.js 20+ (for local frontend, optional)
- Docker + Docker Compose v2 (recommended way to run the full stack)

---

## 2. Project layout

    .
    ├── docker-compose.yml
    ├── README.md
    ├── requirements.txt
    ├── run_stack.sh
    ├── build_docs.sh
    └── interpolator/
        ├── backend/
        │   ├── benchmark_perf.py
        │   ├── Dockerfile
        │   ├── pyproject.toml
        │   ├── main.py              # FastAPI app entry point
        │   ├── fivedreg/            # core Python package
        │   │   ├── __init__.py
        │   │   ├── data.py
        │   │   ├── model.py
        │   │   └── main.py
        │   ├── tests/               # pytest suite
        │   │   ├── test_api.py
        │   │   ├── test_data.py
        │   │   └── test_model.py
        │   └── data/
        │       └── coursework_dataset.pkl
        └── frontend/
            ├── Dockerfile
            ├── package.json
            ├── package-lock.json
            ├── next.config.ts
            └── src/app/
                ├── page.tsx         # home page
                ├── upload/          # dataset upload UI
                ├── train/           # training UI
                └── predict/         # prediction UI

---

## 3. Environment variables

### Frontend

- `NEXT_PUBLIC_BACKEND_URL`

  Used by the frontend to contact the backend API.

  - In Docker, it is set automatically in `docker-compose.yml`:

        environment:
          - NEXT_PUBLIC_BACKEND_URL=http://backend:8000

  - For local development (no Docker), you can optionally create `.env.local`:

        NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000

### Backend

- No additional environment variables are required for the backend in this coursework.

---

## 4. Running with Docker (recommended)

From the **repository root （cx272）**:

    docker compose up --build

This will:

- build and start the **backend** on port `8000`
- build and start the **frontend** on port `3000`

Then open:

- Frontend UI: http://localhost:3000
- Backend docs: http://localhost:8000/docs

To stop the containers:

    docker compose down

> Note: IPs like `http://172.18.x.x:3000` shown in the container logs are  
> internal Docker network addresses. From the host machine, always use  
> `http://localhost:3000` and `http://localhost:8000`.

---

## 5. Running tests

From `interpolator/backend` (optionally inside a virtualenv):

    cd interpolator/backend

    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    pip install --upgrade pip
    pip install -e .           # install backend package
    pip install pytest         # or pip install -e .[dev] if defined

    pytest tests

All tests in `backend/tests` should pass (API + data + model behaviour).

---

## 6. Optional: run without Docker

If you want to run the services manually:

### Backend

    cd interpolator/backend
    source .venv/bin/activate
    uvicorn backend.main:app --host 0.0.0.0 --port 8000

### Frontend

    cd interpolator/frontend
    npm install
    npm run dev

Then visit http://localhost:3000. Make sure the backend is running on port `8000`.

---

## 7. Dataset format and typical workflow

The backend expects a 5-D regression dataset saved as a `.pkl` (preferred) or `.npz`
file containing a dict with:

- `X`: NumPy array of shape `(N, 5)`
- `y`: NumPy array of shape `(N,)`

Typical usage:

1. Open the frontend at http://localhost:3000.
2. Go to **Upload** and upload `coursework_dataset.pkl`.
3. Go to **Train** and click **Start training** (optionally adjust hyperparameters).
4. Go to **Predict**, enter 5-D inputs, and click **Predict** to see the outputs.
