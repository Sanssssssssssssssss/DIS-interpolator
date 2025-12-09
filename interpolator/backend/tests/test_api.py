# interpolator/backend/tests/test_api.py
import io
import pickle

import numpy as np
from fastapi.testclient import TestClient

from backend.main import app 

client = TestClient(app)

def _make_dataset_bytes(n: int = 50, d: int = 5, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = rng.normal(size=n)
    data = {"X": X, "y": y}
    buf = io.BytesIO()
    pickle.dump(data, buf)
    return buf.getvalue()


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "ok"
    assert "has_dataset" in data
    assert "has_model" in data


def test_full_api_flow_upload_train_predict():
    # 1) Upload the dataset
    dataset_bytes = _make_dataset_bytes(n=80, d=5, seed=0)
    files = {"file": ("dummy.pkl", dataset_bytes, "application/octet-stream")}
    resp = client.post("/upload", files=files)

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "uploaded"
    assert data["n_samples"] == 80
    assert data["n_features"] == 5

    # 2) Train the model (with a small number of epochs to ensure fast testing)
    train_payload = {
        "hidden_dims": [16, 8],
        "learning_rate": 0.01,
        "max_epochs": 5,
        "batch_size": 32,
        "weight_decay": 0.0,
    }
    resp = client.post("/train", json=train_payload)
    assert resp.status_code == 200
    train_data = resp.json()
    assert train_data["status"] == "trained"
    assert train_data["n_samples"] == 80
    assert "train_rmse" in train_data
    assert "val_rmse" in train_data

    # 3) Make a prediction
    predict_inputs = {
        "inputs": [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ]
    }
    resp = client.post("/predict", json=predict_inputs)
    assert resp.status_code == 200
    pred_data = resp.json()
    assert pred_data["status"] == "ok"
    assert len(pred_data["predictions"]) == 2
