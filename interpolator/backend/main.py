from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sklearn.metrics import mean_squared_error
from fastapi.middleware.cors import CORSMiddleware


from fivedreg import (
    DataSplits,
    MLPConfig,
    MLPRegressor,
    split_and_standardize,
)

app = FastAPI(
    title="C1 Interpolator API",
    description="FastAPI backend for 5D regression interpolation.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# =======================
#   Global application state
# =======================


@dataclass
class AppState:
    """Holds current dataset, splits and trained model in memory."""

    X: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    splits: Optional[DataSplits] = None
    model: Optional[MLPRegressor] = None
    config: Optional[MLPConfig] = None


STATE = AppState()


# =======================
#   Pydantic schemas
# =======================


class TrainRequest(BaseModel):
    """Hyper-parameters for training the MLP model."""

    hidden_dims: Sequence[int] = (64, 32, 16)
    learning_rate: float = 1e-3
    max_epochs: int = 100
    batch_size: int = 128
    weight_decay: float = 0.0
    val_size: float = 0.1
    test_size: float = 0.1
    random_state: int = 42
    verbose: bool = False


class TrainResponse(BaseModel):
    status: str
    n_samples: int
    n_train: int
    n_val: int
    n_test: int
    train_rmse: float
    val_rmse: float
    config: dict


class PredictRequest(BaseModel):
    # Each input is a float vector of length 5; multiple 
    # samples can be predicted simultaneously.
    inputs: List[Tuple[float, float, float, float, float]]


class PredictResponse(BaseModel):
    status: str = "ok"
    predictions: List[float]


# =======================
#   Helpers
# =======================

import io
import pickle
from pathlib import Path
...
def _load_X_y_from_bytes(filename: str, content: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load (X, y) from an uploaded file.

    Prefer .pkl (as clarified by Boris: DON'T USE .NPZ, use .PKL),
    but also accept .npz for robustness.

    Expected contents:
    - dict-like with keys 'X' and 'y', or 'data' and 'target'.
    """
    suffix = Path(filename).suffix.lower()

    # ---- .pkl case ----
    if suffix == ".pkl":
        obj = pickle.loads(content)
        if isinstance(obj, dict):
            if "X" in obj and "y" in obj:
                X, y = obj["X"], obj["y"]
            elif "data" in obj and "target" in obj:
                X, y = obj["data"], obj["target"]
            else:
                raise ValueError(
                    "Pickle file must contain keys ('X','y') or ('data','target')."
                )
        else:
            raise ValueError("Pickle file must contain a dict with X and y.")

    # ---- .npz case（Compatibility） ----
    elif suffix == ".npz":
        with np.load(io.BytesIO(content)) as npz:
            arrays = dict(npz)
        if "X" in arrays and "y" in arrays:
            X, y = arrays["X"], arrays["y"]
        elif "data" in arrays and "target" in arrays:
            X, y = arrays["data"], arrays["target"]
        else:
            raise ValueError(
                "NPZ file must contain ('X','y') or ('data','target') arrays."
            )

    else:
        raise ValueError("Only .pkl (preferred) and .npz files are supported.")

    # ---- unified postprocessing：transfer to float32、check the shape、 make up for NaN ----
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)

    if X.ndim != 2 or X.shape[1] != 5:
        raise ValueError(f"Expected X to have shape (N, 5), got {X.shape!r}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y must have the same number of samples, "
            f"got {X.shape[0]} and {y.shape[0]}"
        )

    if np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = col_means[inds[1]]

    if np.isnan(y).any():
        y_mean = float(np.nanmean(y))
        y = np.where(np.isnan(y), y_mean, y)

    return X, y



# =======================
#   Endpoints
# =======================


@app.get("/health")
def health_check() -> dict:
    """
    Health-check endpoint.

    Returns basic information about server status and whether a dataset
    and trained model are currently available.
    """
    return {
        "status": "ok",
        "has_dataset": STATE.X is not None,
        "has_model": STATE.model is not None,
    }


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    """
    Upload a 5D dataset.

    Preferred format is a .pkl file (as clarified by the lecturer),
    containing a dict with arrays X (N,5) and y (N,).
    For robustness, .npz with the same keys is also accepted.
    """
    content = await file.read()

    try:
        X, y = _load_X_y_from_bytes(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE.X = X
    STATE.y = y
    STATE.splits = None
    STATE.model = None
    STATE.config = None

    return {
        "status": "uploaded",
        "filename": file.filename,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
    }

@app.post("/train", response_model=TrainResponse)
def train_model(cfg: TrainRequest) -> TrainResponse:
    """
    Train a torch MLP model on the uploaded dataset.

    The dataset must have been uploaded via /upload beforehand.
    """
    if STATE.X is None or STATE.y is None:
        raise HTTPException(
            status_code=400,
            detail="No dataset uploaded. Please POST /upload first.",
        )

    # Split and standardise features
    splits = split_and_standardize(
        STATE.X,
        STATE.y,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
    )

    # Build model config and model
    mlp_config = MLPConfig(
        input_dim=splits.X_train.shape[1],
        hidden_dims=tuple(cfg.hidden_dims),
        output_dim=1,
        learning_rate=cfg.learning_rate,
        max_epochs=cfg.max_epochs,
        batch_size=cfg.batch_size,
        weight_decay=cfg.weight_decay,
        device="cpu",
        verbose=cfg.verbose,
    )

    model = MLPRegressor(mlp_config)
    model.fit(splits.X_train, splits.y_train)

    # Compute simple metrics
    y_train_pred = model.predict(splits.X_train)
    y_val_pred = model.predict(splits.X_val)

    train_rmse = float(
        np.sqrt(mean_squared_error(splits.y_train, y_train_pred))
    )
    val_rmse = float(np.sqrt(mean_squared_error(splits.y_val, y_val_pred)))

    # Update global state
    STATE.splits = splits
    STATE.model = model
    STATE.config = mlp_config

    return TrainResponse(
        status="trained",
        n_samples=int(STATE.X.shape[0]),
        n_train=int(splits.X_train.shape[0]),
        n_val=int(splits.X_val.shape[0]),
        n_test=int(splits.X_test.shape[0]),
        train_rmse=train_rmse,
        val_rmse=val_rmse,
        config={
            "hidden_dims": list(cfg.hidden_dims),
            "learning_rate": cfg.learning_rate,
            "max_epochs": cfg.max_epochs,
            "batch_size": cfg.batch_size,
            "weight_decay": cfg.weight_decay,
        },
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """
    Predict targets for new 5D input vectors.

    Requires that a dataset has been uploaded and a model trained
    via /upload and /train.
    """
    if STATE.model is None or STATE.splits is None:
        raise HTTPException(
            status_code=400,
            detail=(
                "No trained model available. "
                "Please upload a dataset and POST /train first."
            ),
        )

    X_new = np.asarray(req.inputs, dtype=np.float32)
    if X_new.ndim != 2 or X_new.shape[1] != 5:
        raise HTTPException(
            status_code=400,
            detail=f"Expected inputs of shape (N, 5), got {X_new.shape!r}",
        )

    # Use the scaler from training to standardise new data
    X_new_std = STATE.splits.scaler.transform(X_new)
    y_pred = STATE.model.predict(X_new_std)

    return PredictResponse(predictions=y_pred.tolist())
