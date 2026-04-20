"""Tests for engine.explain_cache."""
import importlib
import os

import pytest


@pytest.fixture
def patient():
    return {
        "patient_id": "X", "age": 50, "sex": "F", "bmi": 28.0,
        "smoker": 0, "diabetes": 0, "hypertension": 1,
        "family_history_cancer": 0, "last_checkup_years": 1.0,
    }


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """Fresh cache module with isolated storage per test."""
    monkeypatch.setenv("PCRE_EXPLAIN_CACHE_SIZE", "3")
    from engine import explain_cache as c
    importlib.reload(c)
    c._CACHE_DIR  = str(tmp_path)
    c._CACHE_FILE = os.path.join(str(tmp_path), "cache.jsonl")
    c.clear()
    return c


def test_miss_then_hit(cache, patient):
    assert cache.get(patient, "mammography") is None
    cache.put(patient, "mammography", {"screening": "mammography",
                                       "explanation": "...", "sources": ["a#0"]})
    got = cache.get(patient, "mammography")
    assert got is not None
    assert got["explanation"] == "..."


def test_patient_id_not_part_of_key(cache, patient):
    """Two patients with identical features share a cache entry."""
    cache.put(patient, "hypertension", {"screening": "hypertension",
                                        "explanation": "E1", "sources": []})
    twin = {**patient, "patient_id": "Y"}
    assert cache.get(twin, "hypertension")["explanation"] == "E1"


def test_different_screening_separate_key(cache, patient):
    cache.put(patient, "mammography", {"screening": "mammography",
                                       "explanation": "M", "sources": []})
    assert cache.get(patient, "hypertension") is None


def test_lru_eviction(cache, patient):
    for s in ("mammography", "hypertension", "cholesterol", "lung_cancer"):
        cache.put(patient, s, {"screening": s, "explanation": s, "sources": []})
    # MAX_SIZE=3, first entry should have been evicted
    assert cache.get(patient, "mammography") is None
    assert cache.get(patient, "lung_cancer") is not None


def test_persistence_across_reload(cache, patient):
    cache.put(patient, "mammography", {"screening": "mammography",
                                       "explanation": "persist", "sources": []})
    # Force a reload of the memory store
    cache._MEMORY.clear()
    cache._LOADED = False
    assert cache.get(patient, "mammography")["explanation"] == "persist"
