# CX272 Interpolator Backend

This package contains the reusable `fivedreg` regression code and the FastAPI service used by the project.

## Contents

- `fivedreg/`: dataset utilities, split/standardize helpers, and the MLP regressor
- `main.py`: FastAPI application entry point
- `tests/`: pytest coverage for data, model, and API behavior
- `benchmark_perf.py`: offline performance and profiling script

## API Endpoints

- `GET /health`
- `POST /upload`
- `POST /train`
- `POST /predict`

## Local Run

```bash
cd interpolator/backend
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -e .
uvicorn main:app --host 0.0.0.0 --port 8000
```

Swagger UI is available at `http://localhost:8000/docs`.

## Tests

```bash
cd interpolator/backend
python -m pytest -q
```
