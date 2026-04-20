"""
SQLite-backed patient store.

* Plaintext names are never stored. The `name` field supplied at creation is
  immediately hashed with HMAC-SHA256 (key from `PCRE_NAME_SALT`) and only the
  hex digest is persisted, so the clinic can detect duplicates but the name
  itself is unrecoverable.
* On first use the DB is bootstrapped from the active patient CSV
  (`PCRE_PATIENTS_CSV`, default `data/patients.csv`) so existing synthetic /
  NHANES rows are available without an explicit migration step.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.environ.get(
    "PCRE_DB_PATH",
    os.path.join(_HERE, "pcre.db"),
)
_SECRET = os.environ.get("PCRE_NAME_SALT", "pcre-default-dev-salt").encode()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id            TEXT PRIMARY KEY,
    name_hash             TEXT NOT NULL,
    age                   INTEGER NOT NULL,
    sex                   TEXT NOT NULL,
    bmi                   REAL NOT NULL,
    smoker                INTEGER NOT NULL,
    diabetes              INTEGER NOT NULL,
    hypertension          INTEGER NOT NULL,
    family_history_cancer INTEGER NOT NULL,
    last_checkup_years    REAL NOT NULL,
    created_at            TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS ix_patients_created ON patients(created_at);
"""

_CLINICAL_FIELDS = (
    "age", "sex", "bmi", "smoker", "diabetes", "hypertension",
    "family_history_cancer", "last_checkup_years",
)

_init_lock = threading.Lock()
_initialised = False


def hash_name(name: str) -> str:
    """Deterministic one-way hash. Normalises case + whitespace first."""
    normalised = (name or "").strip().lower().encode("utf-8")
    return hmac.new(_SECRET, normalised, hashlib.sha256).hexdigest()


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH, timeout=5.0, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
    finally:
        con.close()


def init_db(bootstrap_csv: str | None = None) -> None:
    """Create the schema and (once) bootstrap from CSV if the table is empty."""
    global _initialised
    if _initialised and os.path.exists(DB_PATH):
        return
    with _init_lock:
        os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
        with connect() as con:
            con.executescript(_SCHEMA)
            (n,) = con.execute("SELECT COUNT(*) FROM patients").fetchone()
            if n == 0:
                csv_path = bootstrap_csv or os.environ.get(
                    "PCRE_PATIENTS_CSV",
                    os.path.join(_HERE, "patients.csv"),
                )
                if os.path.exists(csv_path):
                    _bootstrap_from_csv(con, csv_path)
        _initialised = True


def _bootstrap_from_csv(con: sqlite3.Connection, path: str) -> int:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    payload = [
        (
            r["patient_id"],
            hash_name(r["patient_id"]),  # placeholder — no real names on file
            int(r["age"]),
            r["sex"],
            float(r["bmi"]),
            int(r["smoker"]),
            int(r["diabetes"]),
            int(r["hypertension"]),
            int(r["family_history_cancer"]),
            float(r["last_checkup_years"]),
        )
        for r in rows
    ]
    con.executemany(
        """INSERT OR IGNORE INTO patients
           (patient_id, name_hash, age, sex, bmi, smoker, diabetes,
            hypertension, family_history_cancer, last_checkup_years)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        payload,
    )
    return len(payload)


def _next_patient_id(con: sqlite3.Connection) -> str:
    row = con.execute(
        "SELECT patient_id FROM patients "
        "WHERE patient_id LIKE 'P_____' "
        "ORDER BY patient_id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return "P00001"
    try:
        n = int(row["patient_id"][1:]) + 1
    except ValueError:
        n = 1
    return f"P{n:05d}"


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "patient_id":            row["patient_id"],
        "age":                   row["age"],
        "sex":                   row["sex"],
        "bmi":                   row["bmi"],
        "smoker":                row["smoker"],
        "diabetes":              row["diabetes"],
        "hypertension":          row["hypertension"],
        "family_history_cancer": row["family_history_cancer"],
        "last_checkup_years":    row["last_checkup_years"],
        "created_at":            row["created_at"],
    }


def add_patient(name: str, **clinical: Any) -> dict[str, Any]:
    """Insert a new patient. `name` is hashed; only the digest is persisted."""
    init_db()
    if not name or not name.strip():
        raise ValueError("name is required (it will be masked before storage)")
    missing = [f for f in _CLINICAL_FIELDS if f not in clinical]
    if missing:
        raise ValueError(f"missing clinical fields: {missing}")

    with connect() as con:
        pid = _next_patient_id(con)
        con.execute(
            """INSERT INTO patients
               (patient_id, name_hash, age, sex, bmi, smoker, diabetes,
                hypertension, family_history_cancer, last_checkup_years)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid,
                hash_name(name),
                int(clinical["age"]),
                clinical["sex"],
                float(clinical["bmi"]),
                int(clinical["smoker"]),
                int(clinical["diabetes"]),
                int(clinical["hypertension"]),
                int(clinical["family_history_cancer"]),
                float(clinical["last_checkup_years"]),
            ),
        )
        row = con.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (pid,)
        ).fetchone()
    return _row_to_dict(row)


def get_patient(patient_id: str) -> dict[str, Any] | None:
    init_db()
    with connect() as con:
        row = con.execute(
            "SELECT * FROM patients WHERE patient_id = ?", (patient_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def delete_patient(patient_id: str) -> bool:
    init_db()
    with connect() as con:
        cur = con.execute(
            "DELETE FROM patients WHERE patient_id = ?", (patient_id,)
        )
    return cur.rowcount > 0


def list_patients(
    limit: int = 100, offset: int = 0, order: str = "created_desc",
) -> list[dict[str, Any]]:
    init_db()
    order_sql = {
        "created_desc":  "created_at DESC, patient_id DESC",
        "created_asc":   "created_at ASC, patient_id ASC",
        "id_asc":        "patient_id ASC",
        "id_desc":       "patient_id DESC",
    }.get(order, "created_at DESC, patient_id DESC")
    with connect() as con:
        rows = con.execute(
            f"SELECT * FROM patients ORDER BY {order_sql} LIMIT ? OFFSET ?",
            (int(limit), int(offset)),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_patients() -> int:
    init_db()
    with connect() as con:
        (n,) = con.execute("SELECT COUNT(*) FROM patients").fetchone()
    return int(n)


def all_ids() -> list[str]:
    init_db()
    with connect() as con:
        return [r["patient_id"] for r in con.execute(
            "SELECT patient_id FROM patients ORDER BY patient_id"
        ).fetchall()]
