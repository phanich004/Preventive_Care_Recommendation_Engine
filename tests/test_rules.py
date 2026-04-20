"""USPSTF rule-engine correctness per screening."""
from data.uspstf_rules import USPSTF_RULES, get_recommendations
from engine.recommender import SCREENING_NAMES, RuleEngine


def test_every_screening_has_rule():
    assert set(USPSTF_RULES.keys()) == set(SCREENING_NAMES)


def test_all_rules_callable():
    for name, rule in USPSTF_RULES.items():
        assert callable(rule), f"{name} is not callable"


def test_mammography_female_50_74(high_risk_patient):
    assert USPSTF_RULES["mammography"](high_risk_patient) is True


def test_mammography_excludes_male(older_male_patient):
    assert USPSTF_RULES["mammography"](older_male_patient) is False


def test_mammography_excludes_young_woman():
    young = {"age": 45, "sex": "F", "bmi": 24, "smoker": 0, "diabetes": 0,
             "hypertension": 0, "family_history_cancer": 0, "last_checkup_years": 1}
    assert USPSTF_RULES["mammography"](young) is False


def test_lung_cancer_requires_smoker_and_55plus(older_male_patient, young_low_risk_patient):
    assert USPSTF_RULES["lung_cancer"](older_male_patient) is True
    assert USPSTF_RULES["lung_cancer"](young_low_risk_patient) is False


def test_diabetes_screening_age_and_bmi(high_risk_patient):
    assert USPSTF_RULES["diabetes_screening"](high_risk_patient) is True
    thin = {**high_risk_patient, "bmi": 22.0}
    assert USPSTF_RULES["diabetes_screening"](thin) is False


def test_obesity_counseling_bmi_threshold(high_risk_patient):
    assert USPSTF_RULES["obesity_counseling"](high_risk_patient) is True
    overweight = {**high_risk_patient, "bmi": 28.0}
    assert USPSTF_RULES["obesity_counseling"](overweight) is False


def test_cervical_cancer_excludes_over_65():
    older = {"age": 67, "sex": "F", "bmi": 25, "smoker": 0, "diabetes": 0,
             "hypertension": 0, "family_history_cancer": 0, "last_checkup_years": 1}
    assert USPSTF_RULES["cervical_cancer"](older) is False


def test_osteoporosis_women_65plus(high_risk_patient, older_male_patient):
    not_quite = {**high_risk_patient, "age": 63}
    assert USPSTF_RULES["osteoporosis"](not_quite) is False
    senior_f = {**high_risk_patient, "age": 70}
    assert USPSTF_RULES["osteoporosis"](senior_f) is True
    assert USPSTF_RULES["osteoporosis"](older_male_patient) is False


def test_rule_engine_matches_getter(high_risk_patient):
    engine_names = set(RuleEngine().recommend_names(high_risk_patient))
    direct_names = set(get_recommendations(high_risk_patient))
    assert engine_names == direct_names


def test_rule_engine_returns_confidence_1(high_risk_patient):
    for r in RuleEngine().recommend(high_risk_patient):
        assert r["confidence"] == 1.0
        assert r["source"] == "rule"


def test_aaa_men_65_75_ever_smoked(older_male_patient, high_risk_patient):
    assert USPSTF_RULES["abdominal_aortic_aneurysm"](older_male_patient) is True
    # Woman: excluded
    assert USPSTF_RULES["abdominal_aortic_aneurysm"](high_risk_patient) is False
    # Male non-smoker: excluded
    nonsmoker = {**older_male_patient, "smoker": 0}
    assert USPSTF_RULES["abdominal_aortic_aneurysm"](nonsmoker) is False
    # Male 80: excluded (outside window)
    too_old = {**older_male_patient, "age": 80}
    assert USPSTF_RULES["abdominal_aortic_aneurysm"](too_old) is False


def test_tobacco_cessation_any_smoker(older_male_patient, young_low_risk_patient):
    assert USPSTF_RULES["tobacco_cessation"](older_male_patient) is True
    assert USPSTF_RULES["tobacco_cessation"](young_low_risk_patient) is False
