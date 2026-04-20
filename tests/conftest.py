"""Shared test fixtures."""
import os
import sys

import pytest

# Ensure project root is importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


@pytest.fixture
def high_risk_patient():
    return {
        "patient_id": "T0001",
        "age": 63,
        "sex": "F",
        "bmi": 32.4,
        "smoker": 1,
        "diabetes": 1,
        "hypertension": 1,
        "family_history_cancer": 1,
        "last_checkup_years": 3.0,
    }


@pytest.fixture
def young_low_risk_patient():
    return {
        "patient_id": "T0002",
        "age": 22,
        "sex": "M",
        "bmi": 22.5,
        "smoker": 0,
        "diabetes": 0,
        "hypertension": 0,
        "family_history_cancer": 0,
        "last_checkup_years": 0.5,
    }


@pytest.fixture
def older_male_patient():
    return {
        "patient_id": "T0003",
        "age": 70,
        "sex": "M",
        "bmi": 26.0,
        "smoker": 1,
        "diabetes": 0,
        "hypertension": 1,
        "family_history_cancer": 0,
        "last_checkup_years": 2.0,
    }
