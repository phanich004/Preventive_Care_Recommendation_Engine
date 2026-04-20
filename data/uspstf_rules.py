"""
USPSTF preventive screening rules.
Each rule is a callable: (patient: dict) -> bool
Returns True when the screening is recommended for that patient.
Patient dict keys: patient_id, age, sex, bmi, smoker, diabetes,
                   hypertension, family_history_cancer, last_checkup_years
"""

USPSTF_RULES: dict[str, callable] = {
    # Breast cancer: biennial mammography for women aged 50-74
    "mammography": lambda p: p["sex"] == "F" and 50 <= p["age"] <= 74,

    # Colorectal cancer: screening for adults aged 45-75
    "colorectal_cancer": lambda p: 45 <= p["age"] <= 75,

    # Lung cancer: annual low-dose CT for heavy smokers aged 55-80
    # Heavy smoker proxy: smoker == 1 and age >= 55 (pack-year history not available)
    "lung_cancer": lambda p: 55 <= p["age"] <= 80 and p["smoker"] == 1,

    # Type 2 diabetes: screen adults 35-70 who are overweight/obese
    "diabetes_screening": lambda p: p["age"] >= 35 and p["bmi"] > 25,

    # Hypertension: screen all adults 18+
    "hypertension": lambda p: p["age"] >= 18,

    # Depression: screen all adults 18+
    "depression_screening": lambda p: p["age"] >= 18,

    # Osteoporosis: screen women 65+ (or younger with elevated risk — simplified here)
    "osteoporosis": lambda p: p["sex"] == "F" and p["age"] >= 65,

    # Cervical cancer: Pap smear every 3 years for women 21-65
    "cervical_cancer": lambda p: p["sex"] == "F" and 21 <= p["age"] <= 65,

    # Cholesterol / lipid disorders: men 35+, women 45+ (higher cardiovascular risk)
    "cholesterol": lambda p: (p["sex"] == "M" and p["age"] >= 35)
                             or (p["sex"] == "F" and p["age"] >= 45),

    # Obesity counseling: adults with BMI >= 30
    "obesity_counseling": lambda p: p["age"] >= 18 and p["bmi"] >= 30,

    # Abdominal aortic aneurysm: one-time ultrasound for men 65-75 who ever smoked
    "abdominal_aortic_aneurysm": lambda p: (
        p["sex"] == "M" and 65 <= p["age"] <= 75 and p["smoker"] == 1
    ),

    # Tobacco-use counselling / cessation for any current or recent smoker
    "tobacco_cessation": lambda p: p["age"] >= 18 and p["smoker"] == 1,
}


def get_recommendations(patient: dict) -> list[str]:
    """Return list of rule names that apply to this patient."""
    return [name for name, rule in USPSTF_RULES.items() if rule(patient)]


if __name__ == "__main__":
    sample = {
        "patient_id": "P00001",
        "age": 55,
        "sex": "F",
        "bmi": 31.2,
        "smoker": 1,
        "diabetes": 0,
        "hypertension": 1,
        "family_history_cancer": 1,
        "last_checkup_years": 2.5,
    }
    recs = get_recommendations(sample)
    print(f"Recommendations for sample patient: {recs}")
