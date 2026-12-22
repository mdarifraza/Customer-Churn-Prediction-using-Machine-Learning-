from fastapi.testclient import TestClient

from api.main import app
from src.data import load_data
from src.features import RAW_COLUMNS

client = TestClient(app)


def sample():
    return load_data()[RAW_COLUMNS].head(3).to_dict("records")


def test_health():
    assert client.get("/health").status_code == 200


def test_predict():
    body = client.post("/predict", json=sample()[0]).json()
    assert 0 <= body["probability"] <= 1 and body["reasons"]


def test_batch():
    assert len(client.post("/predict-batch", json=sample()).json()) == 3


def test_bad_input():
    bad = {**sample()[0], "tenure": -1}
    assert client.post("/predict", json=bad).status_code == 422


def test_advice_returns_playbook_tips():
    body = client.post("/advice", json={"customer": sample()[0], "question": "which offer?"}).json()
    assert body["tips"] and "prediction" in body
