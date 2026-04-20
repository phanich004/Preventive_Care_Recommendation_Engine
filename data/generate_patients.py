import csv
import random

from faker import Faker

fake = Faker()
random.seed(42)

OUTPUT_PATH = "data/patients.csv"
NUM_PATIENTS = 5000

FIELDNAMES = [
    "patient_id",
    "age",
    "sex",
    "bmi",
    "smoker",
    "diabetes",
    "hypertension",
    "family_history_cancer",
    "last_checkup_years",
]


def generate_patient(patient_id: int) -> dict:
    age = random.randint(18, 90)
    sex = random.choice(["M", "F"])
    bmi = round(random.gauss(27.5, 5.5), 1)
    bmi = max(15.0, min(55.0, bmi))

    # Diabetes prevalence increases with age and BMI
    diabetes_prob = 0.05 + (age - 18) / 72 * 0.25 + max(0, (bmi - 25) / 30 * 0.15)
    diabetes = random.random() < diabetes_prob

    # Hypertension prevalence increases with age
    hypertension_prob = 0.05 + (age - 18) / 72 * 0.50
    hypertension = random.random() < hypertension_prob

    # Smoker: ~15% prevalence, skewed slightly younger
    smoker_prob = 0.20 - (age - 18) / 72 * 0.08
    smoker = random.random() < max(0.05, smoker_prob)

    family_history_cancer = random.random() < 0.20

    # Last checkup: most people within 0-5 years, long tail to 20
    last_checkup_years = round(random.expovariate(0.5), 1)
    last_checkup_years = min(last_checkup_years, 20.0)

    return {
        "patient_id": f"P{patient_id:05d}",
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "smoker": int(smoker),
        "diabetes": int(diabetes),
        "hypertension": int(hypertension),
        "family_history_cancer": int(family_history_cancer),
        "last_checkup_years": last_checkup_years,
    }


def main():
    patients = [generate_patient(i + 1) for i in range(NUM_PATIENTS)]
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(patients)
    print(f"Generated {len(patients)} patients -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
