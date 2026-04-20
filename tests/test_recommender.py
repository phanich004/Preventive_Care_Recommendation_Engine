"""Recommender internals: content filter, collaborative filter, hybrid blend."""
import numpy as np
import pytest

from engine.recommender import (
    SCREENING_NAMES,
    SCREENING_PROFILES,
    CollaborativeFilter,
    ContentBasedFilter,
    HybridRecommender,
    _cosine,
)


class TestContentBasedFilter:
    def test_returns_all_screenings(self, high_risk_patient):
        cbf = ContentBasedFilter()
        scores = cbf.score(high_risk_patient)
        assert len(scores) == len(SCREENING_NAMES)
        assert {name for name, _ in scores} == set(SCREENING_NAMES)

    def test_scores_sorted_descending(self, high_risk_patient):
        scores = ContentBasedFilter().score(high_risk_patient)
        vals = [s for _, s in scores]
        assert vals == sorted(vals, reverse=True)

    def test_all_scores_in_unit_interval(self, high_risk_patient):
        for _, s in ContentBasedFilter().score(high_risk_patient):
            assert 0.0 <= s <= 1.0

    def test_smoker_affinity_for_lung_cancer(self):
        smoker = {"patient_id": "x", "age": 65, "sex": "M", "bmi": 25.0,
                  "smoker": 1, "diabetes": 0, "hypertension": 0,
                  "family_history_cancer": 0, "last_checkup_years": 1}
        non = {**smoker, "smoker": 0}
        s1 = dict(ContentBasedFilter().score(smoker))["lung_cancer"]
        s2 = dict(ContentBasedFilter().score(non))["lung_cancer"]
        assert s1 > s2


class TestCollaborativeFilter:
    def test_untrained_raises(self):
        cf = CollaborativeFilter()
        with pytest.raises(RuntimeError):
            cf.predict("P00001", "mammography")

    def test_payload_roundtrip(self):
        payload = {
            "global_mean": 0.5,
            "user_bias": {"u1": 0.1},
            "item_bias": {"mammography": -0.05},
            "user_factors": {"u1": np.array([0.1, 0.2, 0.3])},
            "item_factors": {"mammography": np.array([0.4, 0.5, 0.6])},
        }
        cf = CollaborativeFilter(payload)
        pred = cf.predict("u1", "mammography")
        expected = 0.5 + 0.1 + (-0.05) + float(np.dot([0.1, 0.2, 0.3], [0.4, 0.5, 0.6]))
        assert pred == pytest.approx(np.clip(expected, 0.0, 1.0))

    def test_unknown_user_returns_in_range(self):
        payload = {
            "global_mean": 0.3, "user_bias": {}, "item_bias": {},
            "user_factors": {}, "item_factors": {},
        }
        cf = CollaborativeFilter(payload)
        pred = cf.predict("unknown", "mammography")
        assert 0.0 <= pred <= 1.0


class TestHybridRecommender:
    def test_weights_default_sum_reasonable(self):
        h = HybridRecommender()
        assert 0.5 < h.alpha + h.beta + h.gamma <= 1.0

    def test_top_k_bounds(self, high_risk_patient):
        h = HybridRecommender(alpha=0.6, beta=0.0, gamma=0.4)
        recs = h.recommend(high_risk_patient, top_k=5)
        assert len(recs) <= 5
        for r in recs:
            assert r["screening"] in SCREENING_NAMES
            assert "score" in r and "rule_match" in r

    def test_descending_scores(self, high_risk_patient):
        h = HybridRecommender()
        recs = h.recommend(high_risk_patient, top_k=len(SCREENING_NAMES))
        scores = [r["score"] for r in recs]
        assert scores == sorted(scores, reverse=True)

    def test_rule_match_flag_is_correct(self, high_risk_patient):
        from engine.recommender import RuleEngine
        hits = set(RuleEngine().recommend_names(high_risk_patient))
        for r in HybridRecommender().recommend(high_risk_patient, top_k=10):
            assert r["rule_match"] == (r["screening"] in hits)

    def test_alpha_only_matches_rule_engine(self, high_risk_patient):
        """When gamma=0 and beta=0, top recs should be exactly the rule hits."""
        from engine.recommender import RuleEngine
        hits = set(RuleEngine().recommend_names(high_risk_patient))
        h = HybridRecommender(alpha=1.0, beta=0.0, gamma=0.0)
        recs = h.recommend(high_risk_patient, top_k=len(hits))
        assert {r["screening"] for r in recs} == hits


def test_cosine_basic():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert _cosine(a, b) == pytest.approx(1.0)
    c = np.array([0.0, 1.0, 0.0])
    assert _cosine(a, c) == pytest.approx(0.0)


def test_screening_profiles_complete():
    assert set(SCREENING_PROFILES.keys()) == set(SCREENING_NAMES)
    for name, profile in SCREENING_PROFILES.items():
        assert profile.shape == (7,), f"{name} profile wrong shape"
