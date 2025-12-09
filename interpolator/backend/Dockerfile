# interpolator/backend/Dockerfile

# 1. Base image
FROM python:3.12-slim

# No .pyc files are generated; stdout is flushed immediately.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 2. Install system dependencies: 
#    Git + build dependencies (for numpy/scikit-learn, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 3. Working Directory
WORKDIR /app

# RUN apt-get update && apt-get install -y curl vim && rm -rf /var/lib/apt/lists/*

# 4. Copy project files
COPY . /app

# 5. Install build tools 
#    (corresponding to pip/setuptools/wheel/setuptools_scm)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel setuptools_scm build

# 6. Install runtime dependencies + our own packages (fivedreg + backend modules)
RUN pip install --no-cache-dir .

# 7. Build a wheel in the container 
#    (corresponding to `python -m build`)
#    The generated wheel will be placed in the /app/dist/ directory.
RUN python -m build

# 8. Default behavior: Launch the FastAPI backend
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

