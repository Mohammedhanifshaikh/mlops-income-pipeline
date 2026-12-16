import pytest
from fastapi.testclient import TestClient

from src.api import app

STRONG = {
    "age": 45, "workclass": "Private", "education": "Masters", "education_num": 14,
    "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "race": "White", "sex": "Male",
    "capital_gain": 15000, "capital_loss": 0, "hours_per_week": 60,
    "native_country": "United-States",
}
WEAK = {
    "age": 19, "workclass": "Private", "education": "11th", "education_num": 7,
    "marital_status": "Never-married", "occupation": "Other-service",
    "relationship": "Own-child", "race": "White", "sex": "Female",
    "capital_gain": 0, "capital_loss": 0, "hours_per_week": 20,
    "native_country": "United-States",
}


@pytest.fixture(scope="module")
def client():
    # Using "with" runs the startup hook, which loads the model
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_valid_response(client):
    r = client.post("/predict", json=STRONG)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("<=50K", ">50K")
    assert 0.0 <= body["probability_over_50k"] <= 1.0


def test_model_sanity_strong_profile_scores_higher(client):
    strong = client.post("/predict", json=STRONG).json()["probability_over_50k"]
    weak = client.post("/predict", json=WEAK).json()["probability_over_50k"]
    assert strong > weak


def test_missing_optional_fields_are_handled(client):
    payload = {**STRONG, "workclass": None, "occupation": None, "native_country": None}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


def test_missing_required_field_returns_422(client):
    payload = {k: v for k, v in STRONG.items() if k != "age"}
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("field,value", [
    ("age", 5), ("age", 150), ("hours_per_week", 0), ("capital_gain", -1),
])
def test_out_of_range_values_return_422(client, field, value):
    assert client.post("/predict", json={**STRONG, field: value}).status_code == 422