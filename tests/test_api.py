import json

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest

from telco_churn import api
from telco_churn.dataset import file_sha256

CUSTOMER = {
    "tenure": 12,
    "MonthlyCharges": 69.9,
    "TotalCharges": 820.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
}


@pytest.fixture
def serving_dir(tmp_path, fitted_pipeline):
    artifact = tmp_path / "pipeline.joblib"
    joblib.dump(fitted_pipeline, artifact)
    info = {
        "registered_model": "telco-churn-test",
        "model_version": "7",
        "source_run_id": "synthetic-run",
        "threshold": 0.5,
        "pipeline_sha256": file_sha256(artifact),
    }
    (tmp_path / "model_info.json").write_text(json.dumps(info))
    return tmp_path


@pytest.fixture
def client(serving_dir, monkeypatch):
    monkeypatch.setenv("TELCO_SERVING_DIR", str(serving_dir))
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_reports_loaded_version(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_name": "telco-churn-test",
        "model_version": "7",
        "source_run_id": "synthetic-run",
    }


def test_predict_matches_direct_pipeline(client, fitted_pipeline, sample_features):
    response = client.post("/predict", json=CUSTOMER)

    assert response.status_code == 200
    body = response.json()
    frame = sample_features.head(0).copy()
    frame.loc[0] = list(CUSTOMER.values())
    frame = frame.astype(sample_features.dtypes.to_dict())
    positive = list(fitted_pipeline.classes_).index(1)
    expected = fitted_pipeline.predict_proba(frame)[0, positive]
    assert body["model_version"] == "7"
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] == int(body["churn_probability"] >= 0.5)
    np.testing.assert_allclose(body["churn_probability"], expected, atol=1e-12)


def test_null_total_charges_is_imputed(client):
    response = client.post("/predict", json={**CUSTOMER, "TotalCharges": None})

    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1


def test_unseen_category_is_accepted(client):
    response = client.post("/predict", json={**CUSTOMER, "InternetService": "Satellite"})

    assert response.status_code == 200


@pytest.mark.parametrize("field", list(CUSTOMER))
def test_missing_field_is_422(client, field):
    body = {k: v for k, v in CUSTOMER.items() if k != field}

    response = client.post("/predict", json=body)

    assert response.status_code == 422
    assert ["body", field] in [error["loc"] for error in response.json()["detail"]]


@pytest.mark.parametrize(
    "change",
    [
        {"tenure": -1},
        {"MonthlyCharges": -5.0},
        {"tenure": "twelve"},
        {"Contract": ""},
        {"Churn": "Yes"},
        {"customerID": "C01"},
    ],
)
def test_invalid_or_extra_input_is_422(client, change):
    response = client.post("/predict", json={**CUSTOMER, **change})

    assert response.status_code == 422


def test_missing_artifact_fails_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("TELCO_SERVING_DIR", str(tmp_path))

    with pytest.raises(RuntimeError, match="Serving file not found"):
        with TestClient(api.app):
            pass


def test_tampered_artifact_fails_startup(serving_dir, monkeypatch):
    info_path = serving_dir / "model_info.json"
    info = json.loads(info_path.read_text())
    info["pipeline_sha256"] = "0" * 64
    info_path.write_text(json.dumps(info))
    monkeypatch.setenv("TELCO_SERVING_DIR", str(serving_dir))

    with pytest.raises(RuntimeError, match="does not match pipeline_sha256"):
        with TestClient(api.app):
            pass
