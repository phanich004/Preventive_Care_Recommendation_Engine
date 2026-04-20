"""Tests for the SQLite patient store (data/db.py)."""
import os
import pytest

from data import db as patientdb


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """Point the store at an empty temp SQLite file and reset init state."""
    db_file = tmp_path / "pcre_test.db"
    monkeypatch.setattr(patientdb, "DB_PATH", str(db_file))
    monkeypatch.setattr(patientdb, "_initialised", False)
    # Prevent CSV bootstrap: point at a non-existent file so table stays empty.
    monkeypatch.setenv("PCRE_PATIENTS_CSV", str(tmp_path / "nope.csv"))
    patientdb.init_db()
    yield patientdb
    # reset so subsequent tests importing db get a clean slate
    monkeypatch.setattr(patientdb, "_initialised", False)


_CLINICAL = {
    "age": 45, "sex": "F", "bmi": 27.5, "smoker": 0,
    "diabetes": 0, "hypertension": 1, "family_history_cancer": 0,
    "last_checkup_years": 1.5,
}


def test_hash_name_deterministic():
    assert patientdb.hash_name("Jane Doe") == patientdb.hash_name("jane doe")
    assert patientdb.hash_name("  Jane Doe  ") == patientdb.hash_name("jane doe")
    assert patientdb.hash_name("Jane Doe") != patientdb.hash_name("John Doe")
    # digest is hex sha256 → 64 chars
    assert len(patientdb.hash_name("x")) == 64


def test_hash_name_is_one_way():
    h = patientdb.hash_name("Alice")
    assert "Alice" not in h and "alice" not in h


def test_add_and_get(fresh_db):
    assert fresh_db.count_patients() == 0
    row = fresh_db.add_patient(name="Jane Doe", **_CLINICAL)
    assert row["patient_id"] == "P00001"
    assert row["age"] == 45 and row["sex"] == "F"
    assert "name" not in row and "name_hash" not in row  # never surfaced

    got = fresh_db.get_patient("P00001")
    assert got is not None
    assert got["bmi"] == 27.5


def test_sequential_ids(fresh_db):
    r1 = fresh_db.add_patient(name="A", **_CLINICAL)
    r2 = fresh_db.add_patient(name="B", **_CLINICAL)
    r3 = fresh_db.add_patient(name="C", **_CLINICAL)
    assert [r1["patient_id"], r2["patient_id"], r3["patient_id"]] == [
        "P00001", "P00002", "P00003",
    ]


def test_add_requires_name(fresh_db):
    with pytest.raises(ValueError):
        fresh_db.add_patient(name="", **_CLINICAL)
    with pytest.raises(ValueError):
        fresh_db.add_patient(name="   ", **_CLINICAL)


def test_add_requires_clinical_fields(fresh_db):
    incomplete = dict(_CLINICAL)
    incomplete.pop("bmi")
    with pytest.raises(ValueError):
        fresh_db.add_patient(name="X", **incomplete)


def test_list_and_count(fresh_db):
    for i in range(5):
        fresh_db.add_patient(name=f"p{i}", **_CLINICAL)
    assert fresh_db.count_patients() == 5
    rows = fresh_db.list_patients(limit=3, offset=0, order="id_asc")
    assert [r["patient_id"] for r in rows] == ["P00001", "P00002", "P00003"]
    rows = fresh_db.list_patients(limit=2, offset=3, order="id_asc")
    assert [r["patient_id"] for r in rows] == ["P00004", "P00005"]


def test_list_order_desc(fresh_db):
    for i in range(3):
        fresh_db.add_patient(name=f"p{i}", **_CLINICAL)
    rows = fresh_db.list_patients(limit=10, order="id_desc")
    assert [r["patient_id"] for r in rows] == ["P00003", "P00002", "P00001"]


def test_delete(fresh_db):
    fresh_db.add_patient(name="A", **_CLINICAL)
    fresh_db.add_patient(name="B", **_CLINICAL)
    assert fresh_db.delete_patient("P00001") is True
    assert fresh_db.count_patients() == 1
    assert fresh_db.get_patient("P00001") is None
    # deleting same id again returns False
    assert fresh_db.delete_patient("P00001") is False
    # missing ids return False
    assert fresh_db.delete_patient("NOPE") is False


def test_all_ids(fresh_db):
    for _ in range(3):
        fresh_db.add_patient(name="x", **_CLINICAL)
    assert fresh_db.all_ids() == ["P00001", "P00002", "P00003"]


def test_name_never_persisted(fresh_db):
    fresh_db.add_patient(name="Very Unique Plaintext Name 1234", **_CLINICAL)
    # Read the raw file bytes; the name must not be recoverable.
    with open(fresh_db.DB_PATH, "rb") as f:
        blob = f.read()
    assert b"Very Unique Plaintext Name 1234" not in blob
