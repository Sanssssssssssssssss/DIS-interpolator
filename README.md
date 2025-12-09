# CX272 Interpolator Coursework

This repository implements a small 5-D regression system with:

- a **FastAPI backend** (in `interpolator/backend`)
- a **Next.js frontend** (in `interpolator/frontend`)
- a **pytest test suite** (in `interpolator/backend/tests`)
- a **Docker / docker-compose** setup to run everything reproducibly.

## Quick start (TL;DR)

1. Install Docker and docker compose v2.
2. From the root directory of the repository, run:

        docker compose up --build

3. Open in a browser:

   - Frontend UI: http://localhost:3000  
   - Backend API docs (optional): http://localhost:8000/docs

---

## 1. Requirements

- Python 3.12 (for local backend / tests)
- Node.js 20+ (for local frontend, optional)
- Docker + docker compose v2 (recommended way to run the full stack)

---

## 2. Project layout

    .
    ├── docker-compose.yml
    ├── README.md
    └── interpolator/
        ├── backend/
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

From the **repository root**:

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
