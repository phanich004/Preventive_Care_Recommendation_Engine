"""Unit tests for NHANES field mappers — no network."""
import pandas as pd

from data.load_nhanes import _fhx_cancer, _last_checkup_years, _sex, _yes_no


def test_sex_codes():
    assert _sex(1) == "M"
    assert _sex(2) == "F"
    assert _sex(7) is None
    assert _sex(None) is None


def test_yes_no():
    assert _yes_no(1) == 1
    assert _yes_no(2) == 0
    assert _yes_no(7) == 0   # refused
    assert _yes_no(9) == 0   # don't know
    assert _yes_no(None) == 0


def test_last_checkup_bucket_midpoints():
    assert _last_checkup_years(1) == 0.25
    assert _last_checkup_years(2) == 0.75
    assert _last_checkup_years(3) == 1.5
    assert _last_checkup_years(6) == 10.0
    # Unknown/missing falls back to 2.0
    assert _last_checkup_years(99) == 2.0


def test_fhx_cancer_positive():
    row = pd.Series({"MCQ230A": 15, "MCQ230B": None, "MCQ230C": None})
    assert _fhx_cancer(row) == 1


def test_fhx_cancer_all_missing():
    row = pd.Series({"MCQ230A": None, "MCQ230B": None, "MCQ230C": None})
    assert _fhx_cancer(row) == 0


def test_fhx_cancer_out_of_range():
    # 77=refused, 99=don't know — both should map to 0
    row = pd.Series({"MCQ230A": 77, "MCQ230B": 99, "MCQ230C": None})
    assert _fhx_cancer(row) == 0


def test_fhx_cancer_any_column_counts():
    row = pd.Series({"MCQ230A": 77, "MCQ230B": 22, "MCQ230C": None})
    assert _fhx_cancer(row) == 1
