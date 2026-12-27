<p align="center">
  <img src="./docs/media/wordmark.svg" width="320" alt="">
</p>

<h1 align="center">CX272 Interpolator</h1>

<p align="center">
  <img src="./docs/media/interpolation.webp" width="100%" alt="A blue wireframe surface illustrates interpolation between samples, with the query point marked in orange.">
</p>

<p align="center">
  <strong>Five coordinates in, one prediction out.</strong><br>
  Upload a dataset, train a neural network and try new points in the browser.
</p>

<p align="center">
  <a href="#quick-start"><strong>Start with Docker</strong></a> &nbsp;·&nbsp; <a href="#dataset-and-workflow">Dataset format</a> &nbsp;·&nbsp; <a href="#documentation-tests-and-benchmarks">Benchmarks</a>
</p>

## From training to prediction

<p align="center">
  <a href="docs/_static/train_page.png"><img src="docs/_static/train_page.png" width="386" alt="Training form with network layers, learning rate and batch size."></a>
  <a href="docs/_static/predict_page.png"><img src="docs/_static/predict_page.png" width="386" alt="Prediction form with five coordinates per row."></a>
</p>

Select the hidden layers and learning rate in **Train**. Once training finishes, use **Add another vector** in **Predict** to compare several points in one run.

[See the home screen](docs/_static/home_page.png) · [View the upload form](docs/_static/upload_page.png)

## Highlights

- Reusable `fivedreg` package for dataset loading, preprocessing, training, and inference
- FastAPI backend with `/health`, `/upload`, `/train`, and `/predict` endpoints
- Next.js frontend with a guided Upload -> Train -> Predict workflow
- Docker Compose stack for reproducible local startup
- Sphinx documentation with screenshots, user guide, API reference, and performance notes
- Pytest suite covering data handling, model behavior, and API integration
- Benchmark scripts and plots for training time, memory use, and accuracy scaling

## Architecture

```mermaid
flowchart LR
    A["5D dataset (.pkl / .npz)"] --> B["Next.js frontend"]
    B --> C["FastAPI backend"]
    C --> D["fivedreg package"]
    D --> E["MLP training"]
    D --> F["Prediction pipeline"]
    D --> G["Tests and benchmarks"]
    D --> H["Sphinx docs"]
```

## Repository Layout

```text
cx272/
|-- docker-compose.yml
|-- run_stack.sh
|-- build_docs.sh
|-- requirements.txt
|-- docs/
|   |-- index.rst
|   |-- quickstart.rst
|   |-- installation_deployment.rst
|   |-- user_guide.rst
|   |-- performance.rst
|   `-- _static/
`-- interpolator/
    |-- backend/
    |   |-- main.py
    |   |-- pyproject.toml
    |   |-- README.md
    |   |-- fivedreg/
    |   `-- tests/
    |-- frontend/
    |   |-- src/app/
    |   |-- package.json
    |   `-- README.md
    `-- data/
        `-- coursework_dataset.pkl
```

## Quick Start

### Run the full stack with Docker

From the repository root:

```bash
bash ./run_stack.sh
# or
docker compose up --build
```

Services:

- Frontend: `http://localhost:3000`
- Backend API docs: `http://localhost:8000/docs`

Stop the stack with:

```bash
docker compose down
```

### Build the documentation

```bash
bash ./build_docs.sh
```

The generated site is written to `docs/_build/html/index.html`.

## Local Development

### Backend

```bash
cd interpolator/backend
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -e .
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd interpolator/frontend
npm install
echo NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000 > .env.local
npm run dev
```

## Dataset and Workflow

The backend accepts a dataset stored as `.pkl` or `.npz` containing:

- `X`: NumPy array with shape `(N, 5)`
- `y`: NumPy array with shape `(N,)`

Typical usage flow:

1. Open `http://localhost:3000`
2. Upload `interpolator/data/coursework_dataset.pkl`
3. Configure hyperparameters and train the MLP regressor
4. Submit new 5D inputs to generate predictions

## Documentation, Tests, and Benchmarks

- Docs source: `docs/`
- Build docs: `bash ./build_docs.sh`
- Run backend tests:

```bash
cd interpolator/backend
python -m pytest -q
```

- Run performance benchmark:

```bash
python interpolator/backend/benchmark_perf.py --quiet --repeats 5 --min-n 1000 --max-n 15000 --step 1000
```

The current benchmark outputs in `interpolator/backend/performance_outputs/` show a CPU-only training pipeline that stays interactive for inference while scaling training roughly linearly with dataset size.

## Tech Stack

- Python 3.12
- FastAPI
- NumPy, scikit-learn, PyTorch
- Next.js 16, React 19, TypeScript
- Docker and Docker Compose
- Sphinx
- Pytest

## License

MIT. See [LICENSE](LICENSE).
