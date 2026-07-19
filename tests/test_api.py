"""HTTP-contract tests for readiness, validation, and corrected inference."""

from fastapi.testclient import TestClient

from src.api import app as api
from src.features import MODEL_FEATURE_COUNT


VALID_REQUEST = {
    "date": "2020-05-15",
    "min_temperature": 12.0,
    "max_temperature": 22.0,
    "solar_exposure": 15.0,
    "rainfall": 0.0,
    "school_day": "Y",
    "holiday": "N",
    "RRP": 45.0,
    "RRP_positive": 45.0,
    "RRP_negative": 0.0,
    "frac_at_neg_RRP": 0.0,
}


def test_missing_model_returns_503(monkeypatch):
    monkeypatch.setattr(api.model_manager, "load_model", lambda path: None)
    monkeypatch.setattr(api.model_manager, "model", None)
    with TestClient(api.app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "Model not loaded"}


def test_invalid_request_returns_422(monkeypatch):
    monkeypatch.setattr(api.model_manager, "load_model", lambda path: None)
    monkeypatch.setattr(api.model_manager, "model", object())
    payload = {**VALID_REQUEST, "rainfall": -1.0}
    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_valid_corrected_prediction_uses_13_features(monkeypatch):
    monkeypatch.setattr(api.model_manager, "load_model", lambda path: None)
    monkeypatch.setattr(api.model_manager, "model", object())
    monkeypatch.setattr(api.model_manager, "model_version", "test-leakage-free")
    monkeypatch.setattr(api.model_manager, "predict", lambda features: 123456.78)
    with TestClient(api.app) as client:
        response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    assert response.json()["predicted_demand"] == 123456.78
    assert response.json()["features_used"] == MODEL_FEATURE_COUNT == 13
