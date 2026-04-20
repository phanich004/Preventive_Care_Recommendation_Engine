"""
Evaluation of HybridRecommender against RuleEngine ground truth.

Metrics computed per patient, then averaged:
  Precision@3  — fraction of top-3 hybrid recommendations that are rule-positive
  Recall@3     — fraction of rule-positive screenings captured in top-3
  NDCG@5       — normalized discounted cumulative gain at rank 5

Results are sliced by age group (18-35, 35-55, 55+) and sex.
"""

import csv
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.recommender import SCREENING_NAMES, HybridRecommender, RuleEngine

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    top = recommended[:k]
    return sum(1 for s in top if s in relevant) / k if k else 0.0


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0  # nothing to recall; vacuously perfect
    top = recommended[:k]
    return sum(1 for s in top if s in relevant) / len(relevant)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    def dcg(items):
        return sum(
            (1.0 if items[i] in relevant else 0.0) / math.log2(i + 2)
            for i in range(min(k, len(items)))
        )

    ideal = list(relevant) + [s for s in SCREENING_NAMES if s not in relevant]
    idcg = dcg(ideal)
    return dcg(recommended) / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _cast(row: dict) -> dict:
    return {
        "patient_id": row["patient_id"],
        "age": int(row["age"]),
        "sex": row["sex"],
        "bmi": float(row["bmi"]),
        "smoker": int(row["smoker"]),
        "diabetes": int(row["diabetes"]),
        "hypertension": int(row["hypertension"]),
        "family_history_cancer": int(row["family_history_cancer"]),
        "last_checkup_years": float(row["last_checkup_years"]),
    }


def load_patients(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return [_cast(row) for row in csv.DictReader(f)]


# ---------------------------------------------------------------------------
# Age-group / sex slicing
# ---------------------------------------------------------------------------

def age_group(age: int) -> str:
    if age < 35:
        return "18-34"
    if age < 55:
        return "35-54"
    return "55+"


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(csv_path: str | None = None, k_prec_rec: int = 3, k_ndcg: int = 5):
    if csv_path is None:
        csv_path = os.environ.get("PCRE_PATIENTS_CSV", "data/patients.csv")
    patients = load_patients(csv_path)
    hybrid = HybridRecommender()
    rule_engine = RuleEngine()

    # Buckets: overall + age groups + sex
    buckets: dict[str, list[dict]] = {
        "overall": [],
        "age:18-34": [], "age:35-54": [], "age:55+": [],
        "sex:M": [], "sex:F": [],
    }

    for p in patients:
        relevant = set(rule_engine.recommend_names(p))
        hybrid_recs = [r["screening"] for r in hybrid.recommend(p, top_k=10)]

        metrics = {
            "p3": precision_at_k(hybrid_recs, relevant, k_prec_rec),
            "r3": recall_at_k(hybrid_recs, relevant, k_prec_rec),
            "ndcg5": ndcg_at_k(hybrid_recs, relevant, k_ndcg),
        }

        buckets["overall"].append(metrics)
        buckets[f"age:{age_group(p['age'])}"].append(metrics)
        buckets[f"sex:{p['sex']}"].append(metrics)

    # ---------------------------------------------------------------------------
    # Print summary table
    # ---------------------------------------------------------------------------
    col_w = [22, 10, 10, 10, 8]
    sep = "  ".join("-" * w for w in col_w)

    def fmt_row(label, rows):
        n = len(rows)
        p3 = statistics.mean(r["p3"] for r in rows)
        r3 = statistics.mean(r["r3"] for r in rows)
        nd = statistics.mean(r["ndcg5"] for r in rows)
        return (
            f"{label:<{col_w[0]}}"
            f"  {p3:>{col_w[1]}.4f}"
            f"  {r3:>{col_w[2]}.4f}"
            f"  {nd:>{col_w[3]}.4f}"
            f"  {n:>{col_w[4]}}"
        )

    print("\n" + "=" * sum(col_w + [2 * (len(col_w) - 1)]))
    print("  Hybrid Recommender Evaluation — HybridRecommender vs RuleEngine ground truth")
    print("=" * sum(col_w + [2 * (len(col_w) - 1)]))
    print(
        f"{'Slice':<{col_w[0]}}"
        f"  {'Prec@3':>{col_w[1]}}"
        f"  {'Rec@3':>{col_w[2]}}"
        f"  {'NDCG@5':>{col_w[3]}}"
        f"  {'N':>{col_w[4]}}"
    )
    print(sep)

    slice_order = [
        ("overall",   "Overall"),
        ("age:18-34", "Age 18-34"),
        ("age:35-54", "Age 35-54"),
        ("age:55+",   "Age 55+"),
        ("sex:M",     "Sex: Male"),
        ("sex:F",     "Sex: Female"),
    ]

    prev_group = None
    for key, label in slice_order:
        group = key.split(":")[0]
        if prev_group and group != prev_group:
            print(sep)
        print(fmt_row(label, buckets[key]))
        prev_group = group

    print("=" * sum(col_w + [2 * (len(col_w) - 1)]))
    print()


if __name__ == "__main__":
    evaluate()
