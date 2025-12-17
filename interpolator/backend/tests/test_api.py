# interpolator/backend/tests/test_api.py
import io
import pickle
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app, STATE

# -------------------------
# Fixtures: client + reset global STATE
# -------------------------

@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def _reset_state():
    STATE.X = None
    STATE.y = None
    STATE.splits = None
    STATE.model = None
    STATE.config = None
    yield
    STATE.X = None
    STATE.y = None
    STATE.splits = None
    STATE.model = None
    STATE.config = None


# -------------------------
# Helpers
# -------------------------

def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_xy(n: int = 50, d: int = 5, seed: int = 0, *, with_nans: bool = False):
    r = _rng(seed)
    X = r.normal(size=(n, d)).astype(np.float32)
    y = r.normal(size=n).astype(np.float32)

    if with_nans:
        X[0, 0] = np.nan
        X[1, 3] = np.nan
        y[2] = np.nan
    return X, y


def _pkl_bytes(obj) -> bytes:
    return pickle.dumps(obj)


def _npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _upload(client: TestClient, filename: str, content: bytes):
    files = {"file": (filename, content, "application/octet-stream")}
    return client.post("/upload", files=files)


def _quick_train(client: TestClient, *, max_epochs: int = 1):
    payload = {
        "hidden_dims": [16, 8],
        "learning_rate": 1e-2,
        "max_epochs": max_epochs,
        "batch_size": 32,
        "weight_decay": 0.0,
        "val_size": 0.1,
        "test_size": 0.1,
        "random_state": 42,
        "verbose": False,
    }
    return client.post("/train", json=payload)


# -------------------------
# Tests
# -------------------------

def test_health_initial_state(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["has_dataset"] is False
    assert data["has_model"] is False


@pytest.mark.parametrize(
    "filename,content_builder",
    [
        ("dummy.pkl", lambda X, y: _pkl_bytes({"X": X, "y": y})),
        ("dummy.pkl", lambda X, y: _pkl_bytes({"data": X, "target": y})),
        ("dummy.npz", lambda X, y: _npz_bytes(X=X, y=y)),
        ("dummy.npz", lambda X, y: _npz_bytes(data=X, target=y)),
    ],
)
def test_upload_accepts_multiple_formats(client: TestClient, filename, content_builder):
    X, y = _make_xy(n=40, d=5, seed=0)
    content = content_builder(X, y)
    resp = _upload(client, filename, content)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "uploaded"
    assert data["n_features"] == 5
    assert data["n_samples"] == 40

    # health reflects dataset presence
    h = client.get("/health").json()
    assert h["has_dataset"] is True
    assert h["has_model"] is False


def test_upload_imputes_nans(client: TestClient):
    X, y = _make_xy(n=30, d=5, seed=1, with_nans=True)
    resp = _upload(client, "nan.pkl", _pkl_bytes({"X": X, "y": y}))
    assert resp.status_code == 200

    # sanity: server state should contain finite numbers (postprocessing happened)
    assert STATE.X is not None and STATE.y is not None
    assert np.isfinite(STATE.X).all()
    assert np.isfinite(STATE.y).all()


@pytest.mark.parametrize(
    "filename,content",
    [
        ("dummy.txt", _pkl_bytes({"X": np.zeros((10, 5)), "y": np.zeros(10)})),  # wrong suffix
        ("dummy.pkl", _pkl_bytes({"X": np.zeros((10, 5))})),                    # missing y
        ("dummy.pkl", _pkl_bytes({"X": np.zeros((10, 4)), "y": np.zeros(10)})), # wrong feature dim
        ("dummy.pkl", _pkl_bytes({"X": np.zeros((10, 5)), "y": np.zeros(9)})),  # length mismatch
        ("dummy.npz", _npz_bytes(foo=np.zeros((10, 5)), bar=np.zeros(10))),     # wrong keys
    ],
)
def test_upload_rejects_bad_files(client: TestClient, filename, content):
    resp = _upload(client, filename, content)
    assert resp.status_code == 400


def test_train_without_upload_returns_400(client: TestClient):
    resp = client.post("/train", json={"max_epochs": 1})
    assert resp.status_code == 400


def test_predict_without_train_returns_400(client: TestClient):
    resp = client.post("/predict", json={"inputs": [[0, 0, 0, 0, 0]]})
    assert resp.status_code == 400


def test_train_happy_path_sets_model_state(client: TestClient):
    X, y = _make_xy(n=60, d=5, seed=2)
    assert _upload(client, "dummy.pkl", _pkl_bytes({"X": X, "y": y})).status_code == 200

    resp = _quick_train(client, max_epochs=1)
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "trained"
    assert data["n_samples"] == 60
    assert "train_rmse" in data
    assert "val_rmse" in data
    assert isinstance(data["config"], dict)

    h = client.get("/health").json()
    assert h["has_dataset"] is True
    assert h["has_model"] is True


@pytest.mark.parametrize(
    "bad_inputs",
    [
        [1, 2, 3, 4],                 # not (N,5)
        [[1, 2, 3, 4]],               # (1,4)
        [[1, 2, 3, 4, 5, 6]],         # (1,6)
        "not a list",                 # wrong type => pydantic validation error (422)
    ],
)
def test_predict_rejects_bad_input_shapes(client: TestClient, bad_inputs):
    # prepare trained model
    X, y = _make_xy(n=50, d=5, seed=3)
    _upload(client, "dummy.pkl", _pkl_bytes({"X": X, "y": y}))
    _quick_train(client, max_epochs=1)

    resp = client.post("/predict", json={"inputs": bad_inputs})
    assert resp.status_code in (400, 422)


def test_full_api_flow_upload_train_predict(client: TestClient):
    # upload
    X, y = _make_xy(n=80, d=5, seed=4)
    resp = _upload(client, "dummy.pkl", _pkl_bytes({"X": X, "y": y}))
    assert resp.status_code == 200

    # train (keep quick)
    resp = _quick_train(client, max_epochs=2)
    assert resp.status_code == 200

    # predict
    predict_inputs = {
        "inputs": [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ]
    }
    resp = client.post("/predict", json=predict_inputs)
    assert resp.status_code == 200
    pred = resp.json()
    assert pred["status"] == "ok"
    assert len(pred["predictions"]) == 2
    assert all(np.isfinite(pred["predictions"]))


def test_upload_after_training_resets_model(client: TestClient):
    X, y = _make_xy(n=40, d=5, seed=5)
    _upload(client, "a.pkl", _pkl_bytes({"X": X, "y": y}))
    _quick_train(client, max_epochs=1)
    assert client.get("/health").json()["has_model"] is True

    # upload new dataset should clear model state
    X2, y2 = _make_xy(n=30, d=5, seed=6)
    _upload(client, "b.pkl", _pkl_bytes({"X": X2, "y": y2}))
    h = client.get("/health").json()
    assert h["has_dataset"] is True
    assert h["has_model"] is False
