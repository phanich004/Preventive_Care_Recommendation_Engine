"""
Demo: run HybridRecommender + GuidelineRAG end-to-end on one patient.
Prints each top recommendation alongside a grounded natural-language explanation.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.rag import GuidelineRAG
from engine.recommender import CollaborativeFilter, HybridRecommender, RuleEngine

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


def main():
    svd_path = os.path.join(os.path.dirname(__file__), "svd_model.pkl")
    cf = CollaborativeFilter.load() if os.path.exists(svd_path) else None
    hybrid = HybridRecommender(alpha=0.6, beta=(0.1 if cf else 0.0), gamma=0.4, cf=cf)
    rag = GuidelineRAG()
    rule_engine = RuleEngine()

    print("\nPatient:", {k: PATIENT[k] for k in
          ["patient_id", "age", "sex", "bmi", "smoker", "diabetes",
           "hypertension", "family_history_cancer"]})

    rule_hits = set(rule_engine.recommend_names(PATIENT))
    recs = hybrid.recommend(PATIENT, top_k=3)

    for r in recs:
        sc = r["screening"]
        tag = "*" if sc in rule_hits else " "
        print(f"\n{'='*70}")
        print(f"  {tag} {sc}   (hybrid_score={r['score']:.3f})")
        print("=" * 70)
        result = rag.explain(PATIENT, sc)
        print(result["explanation"])
        print(f"\n  sources: {', '.join(result['sources'])}")

    print("\n(* = rule-engine match)\n")


if __name__ == "__main__":
    main()
