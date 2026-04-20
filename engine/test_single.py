"""
Sanity check: run all three engines on a single hardcoded patient and print results.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.recommender import (
    SCREENING_NAMES,
    CollaborativeFilter,
    ContentBasedFilter,
    HybridRecommender,
    RuleEngine,
)

PATIENT = {
    "patient_id": "P00042",
    "age": 63,
    "sex": "F",
    "bmi": 29.4,
    "smoker": 0,
    "diabetes": 1,
    "hypertension": 1,
    "family_history_cancer": 1,
    "last_checkup_years": 2.5,
}

SEP = "-" * 52

def _header(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

def main():
    print(f"\nPatient: {PATIENT['patient_id']}  "
          f"age={PATIENT['age']}  sex={PATIENT['sex']}  "
          f"bmi={PATIENT['bmi']}  smoker={PATIENT['smoker']}  "
          f"diabetes={PATIENT['diabetes']}  htn={PATIENT['hypertension']}  "
          f"fhx={PATIENT['family_history_cancer']}  "
          f"last_checkup={PATIENT['last_checkup_years']}y")

    # 1. Rule Engine
    _header("Rule Engine")
    rule_hits = RuleEngine().recommend(PATIENT)
    if rule_hits:
        for r in rule_hits:
            print(f"  {'*':1s} {r['screening']:28s}  conf={r['confidence']:.2f}")
    else:
        print("  (no rules matched)")

    # 2. Content-Based Filter
    _header("Content-Based Filter  (top 5)")
    for r in ContentBasedFilter().recommend(PATIENT, top_k=5):
        print(f"    {r['screening']:28s}  score={r['confidence']:.4f}")

    # 3. Collaborative Filter (if model is saved)
    svd_path = os.path.join(os.path.dirname(__file__), "svd_model.pkl")
    cf = None
    if os.path.exists(svd_path):
        _header("Collaborative Filter  (top 5, SVD)")
        cf = CollaborativeFilter.load()
        collab = sorted(
            [(s, cf.predict(PATIENT["patient_id"], s)) for s in SCREENING_NAMES],
            key=lambda x: x[1],
            reverse=True,
        )
        for name, est in collab[:5]:
            print(f"    {name:28s}  est={est:.4f}")
    else:
        print(f"\n[skip] SVD model not found at {svd_path}")

    # 4. Hybrid Recommender
    beta = 0.1 if cf is not None else 0.0
    alpha = 0.6 if cf is None else 0.5
    gamma = 1.0 - alpha - beta
    _header(f"Hybrid  (alpha={alpha}, beta={beta}, gamma={gamma:.1f})  top 5")
    hybrid = HybridRecommender(alpha=alpha, beta=beta, gamma=gamma, cf=cf)
    for r in hybrid.recommend(PATIENT, top_k=5):
        tag = "*" if r["rule_match"] else " "
        print(f"  {tag} {r['screening']:28s}  score={r['score']:.4f}")

    print("\n  (* = rule-engine match)\n")


if __name__ == "__main__":
    main()
