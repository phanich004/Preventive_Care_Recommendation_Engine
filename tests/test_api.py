"""API endpoint tests — uses FastAPI TestClient, no network, no LLM."""
import pytest
from fastapi.testclient import TestClient

from api.main import app
from data import db as patientdb

client = TestClient(app)


_NEW_PATIENT = {
    "name": "Test Patient Alpha",
    "age": 50, "sex": "F", "bmi": 26.0,
    "smoker": 0, "diabetes": 0, "hypertension": 1,
    "family_history_cancer": 0, "last_checkup_years": 1.0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["n_screenings"] >= 10


def test_screenings():
    r = client.get("/screenings")
    assert r.status_code == 200
    names = r.json()["screenings"]
    assert "mammography" in names
    assert "hypertension" in names


def test_get_patient_found():
    r = client.get("/patients/P00001")
    # Using synthetic file by default; P00001 should exist
    if r.status_code == 404:
        pytest.skip("patient file not present in this env")
    assert r.status_code == 200
    data = r.json()
    assert data["patient_id"] == "P00001"
    assert "age" in data and "bmi" in data


def test_get_patient_missing():
    r = client.get("/patients/NONEXISTENT_ID")
    assert r.status_code == 404


def test_recommend_basic(high_risk_patient):
    r = client.post("/recommend", json={"patient": high_risk_patient, "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["patient_id"] == high_risk_patient["patient_id"]
    assert len(data["recommendations"]) == 3
    for rec in data["recommendations"]:
        assert 0 <= rec["score"] <= 2.0
        assert isinstance(rec["rule_match"], bool)


def test_recommend_custom_weights(high_risk_patient):
    r = client.post("/recommend", json={
        "patient": high_risk_patient, "top_k": 5,
        "alpha": 1.0, "beta": 0.0, "gamma": 0.0,
    })
    assert r.status_code == 200
    weights = r.json()["weights"]
    assert weights == {"alpha": 1.0, "beta": 0.0, "gamma": 0.0}


def test_recommend_validation_bad_sex(high_risk_patient):
    bad = {**high_risk_patient, "sex": "X"}
    r = client.post("/recommend", json={"patient": bad})
    assert r.status_code == 422


def test_recommend_validation_bad_bmi(high_risk_patient):
    bad = {**high_risk_patient, "bmi": 500}
    r = client.post("/recommend", json={"patient": bad})
    assert r.status_code == 422


def test_explain_unknown_screening(high_risk_patient):
    r = client.post("/explain", json={
        "patient": high_risk_patient, "screening": "does_not_exist",
    })
    assert r.status_code == 400


# ---------- CRUD endpoints ----------

def test_list_patients_pagination():
    r = client.get("/patients?limit=3&offset=0&order=id_asc")
    assert r.status_code == 200
    data = r.json()
    assert data["limit"] == 3 and data["offset"] == 0
    assert data["total"] >= 3
    assert len(data["patients"]) == 3
    assert data["patients"][0]["patient_id"] == "P00001"


def test_list_patients_limit_clamped():
    r = client.get("/patients?limit=5000")
    assert r.status_code == 200
    assert r.json()["limit"] == 500  # max cap


def test_create_and_delete_patient():
    payload = dict(_NEW_PATIENT, name="API Test Patient Beta")
    before = patientdb.count_patients()

    r = client.post("/patients", json=payload)
    assert r.status_code == 201
    body = r.json()
    pid = body["patient_id"]
    assert pid.startswith("P")
    # Response must not leak the name or name_hash
    assert "name" not in body and "name_hash" not in body
    assert body["age"] == payload["age"] and body["sex"] == payload["sex"]

    assert patientdb.count_patients() == before + 1

    # GET by id works
    g = client.get(f"/patients/{pid}")
    assert g.status_code == 200
    assert g.json()["patient_id"] == pid

    # DELETE
    d = client.delete(f"/patients/{pid}")
    assert d.status_code == 204
    assert patientdb.count_patients() == before

    # deleting again → 404
    d2 = client.delete(f"/patients/{pid}")
    assert d2.status_code == 404


def test_create_validation_rejects_bad_sex():
    bad = dict(_NEW_PATIENT, sex="X")
    r = client.post("/patients", json=bad)
    assert r.status_code == 422


def test_create_validation_requires_name():
    bad = dict(_NEW_PATIENT, name="")
    r = client.post("/patients", json=bad)
    assert r.status_code == 422


def test_metrics_endpoint():
    r = client.get("/metrics")
    # 200 when prometheus_client is installed; 501 otherwise. Either is fine.
    assert r.status_code in (200, 501)
    if r.status_code == 200:
        assert "pcre_requests_total" in r.text
