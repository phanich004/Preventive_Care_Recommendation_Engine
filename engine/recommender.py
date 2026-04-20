"""
Preventive care recommendation engine.

Four classes:
  RuleEngine           — deterministic USPSTF rule application (confidence=1.0)
  ContentBasedFilter   — cosine similarity between patient features and screening profiles
  CollaborativeFilter  — SVD-based CF trained on rule-engine interaction matrix
  HybridRecommender    — weighted blend of all three (alpha/beta/gamma), with grid search
"""

import math
import os
import random
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.uspstf_rules import USPSTF_RULES

# ---------------------------------------------------------------------------
# Screening profile vectors
# ---------------------------------------------------------------------------
# Each screening is described by a 7-element profile matching the patient
# feature vector: [age_norm, sex_bin, bmi_norm, smoker, diabetes,
#                  hypertension, family_history_cancer]
#
# age_norm  : ideal age center mapped to [0,1] over range 18-90
# sex_bin   : 0=male-specific, 0.5=neutral, 1=female-specific
# bmi_norm  : ideal BMI center mapped to [0,1] over range 15-55
# remaining : risk-factor weights in [0,1]

_AGE_MIN, _AGE_MAX = 18.0, 90.0
_BMI_MIN, _BMI_MAX = 15.0, 55.0


def _anorm(age: float) -> float:
    return (age - _AGE_MIN) / (_AGE_MAX - _AGE_MIN)


def _bnorm(bmi: float) -> float:
    return (bmi - _BMI_MIN) / (_BMI_MAX - _BMI_MIN)


# fmt: off
SCREENING_PROFILES: dict[str, np.ndarray] = {
    #                              age_n          sex    bmi_n          smk   diab  htn   fhx
    "mammography":        np.array([_anorm(62),   1.0,   _bnorm(27.5),  0.1,  0.1,  0.1,  0.4]),
    "colorectal_cancer":  np.array([_anorm(60),   0.5,   _bnorm(27.5),  0.2,  0.2,  0.1,  0.6]),
    "lung_cancer":        np.array([_anorm(67),   0.5,   _bnorm(25.0),  1.0,  0.1,  0.1,  0.3]),
    "diabetes_screening": np.array([_anorm(52),   0.5,   _bnorm(32.0),  0.2,  1.0,  0.4,  0.2]),
    "hypertension":       np.array([_anorm(45),   0.5,   _bnorm(27.5),  0.2,  0.3,  1.0,  0.1]),
    "depression_screening":np.array([_anorm(40),  0.5,   _bnorm(27.5),  0.2,  0.2,  0.2,  0.1]),
    "osteoporosis":       np.array([_anorm(72),   1.0,   _bnorm(22.0),  0.1,  0.1,  0.1,  0.2]),
    "cervical_cancer":    np.array([_anorm(43),   1.0,   _bnorm(27.5),  0.1,  0.1,  0.1,  0.3]),
    "cholesterol":        np.array([_anorm(52),   0.3,   _bnorm(27.5),  0.3,  0.3,  0.4,  0.2]),
    "obesity_counseling":       np.array([_anorm(45), 0.5, _bnorm(35.0), 0.2, 0.4, 0.4, 0.1]),
    "abdominal_aortic_aneurysm":np.array([_anorm(70), 0.0, _bnorm(27.5), 1.0, 0.2, 0.3, 0.1]),
    "tobacco_cessation":        np.array([_anorm(45), 0.5, _bnorm(27.5), 1.0, 0.2, 0.2, 0.1]),
}
# fmt: on

SCREENING_NAMES: list[str] = list(SCREENING_PROFILES.keys())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. Rule Engine
# ---------------------------------------------------------------------------

class RuleEngine:
    """Applies USPSTF rules deterministically; all matched rules get confidence 1.0."""

    def recommend(self, patient: dict[str, Any]) -> list[dict[str, Any]]:
        results = []
        for name, rule in USPSTF_RULES.items():
            if rule(patient):
                results.append({"screening": name, "confidence": 1.0, "source": "rule"})
        return results

    def recommend_names(self, patient: dict[str, Any]) -> list[str]:
        return [r["screening"] for r in self.recommend(patient)]


# ---------------------------------------------------------------------------
# 2. Content-Based Filter
# ---------------------------------------------------------------------------

class ContentBasedFilter:
    """
    Featurizes the patient and each screening profile into the same 7-D space,
    then ranks screenings by cosine similarity.
    """

    def _featurize_patient(self, patient: dict[str, Any]) -> np.ndarray:
        age_n = (float(patient["age"]) - _AGE_MIN) / (_AGE_MAX - _AGE_MIN)
        sex_b = 1.0 if patient["sex"] == "F" else 0.0
        bmi_n = (float(patient["bmi"]) - _BMI_MIN) / (_BMI_MAX - _BMI_MIN)
        smoker = float(patient["smoker"])
        diabetes = float(patient["diabetes"])
        hypertension = float(patient["hypertension"])
        fhx = float(patient["family_history_cancer"])
        return np.array([age_n, sex_b, bmi_n, smoker, diabetes, hypertension, fhx])

    def score(self, patient: dict[str, Any]) -> list[tuple[str, float]]:
        """Return (screening_name, cosine_score) sorted descending."""
        pv = self._featurize_patient(patient)
        scores = [
            (name, _cosine(pv, profile))
            for name, profile in SCREENING_PROFILES.items()
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def recommend(self, patient: dict[str, Any], top_k: int = 10) -> list[dict[str, Any]]:
        return [
            {"screening": name, "confidence": score, "source": "cbf"}
            for name, score in self.score(patient)[:top_k]
        ]


# ---------------------------------------------------------------------------
# 3. Collaborative Filter (SVD via scikit-surprise)
# ---------------------------------------------------------------------------

class CollaborativeFilter:
    """
    SVD trained on a binary patient-screening interaction matrix derived from
    the rule engine: rating=1 if the rule engine recommends the screening for
    that patient, 0 otherwise.

    The trained model is saved as plain numpy arrays (no surprise dependency
    at load/inference time), so it works across any Python/NumPy environment.
    SVD estimate: global_mean + bu[u] + bi[i] + pu[u] · qi[i]
    """

    _MODEL_PATH = os.environ.get(
        "PCRE_SVD_MODEL",
        os.path.join(os.path.dirname(__file__), "svd_model.pkl"),
    )

    def __init__(self, payload: "dict | None" = None) -> None:
        # Populated by fit(), load(), or passing a payload dict directly
        self._global_mean: float = 0.0
        self._user_bias: dict[str, float] = {}
        self._item_bias: dict[str, float] = {}
        self._user_factors: dict[str, np.ndarray] = {}
        self._item_factors: dict[str, np.ndarray] = {}
        self._trained: bool = False
        if payload is not None:
            self._apply_payload(payload)

    def _apply_payload(self, payload: "dict | CollaborativeFilter") -> None:
        if isinstance(payload, CollaborativeFilter):
            # CollaborativeFilter(other_cf_instance) — copy state across
            self._global_mean  = payload._global_mean
            self._user_bias    = payload._user_bias
            self._item_bias    = payload._item_bias
            self._user_factors = payload._user_factors
            self._item_factors = payload._item_factors
        else:
            self._global_mean  = payload["global_mean"]
            self._user_bias    = payload["user_bias"]
            self._item_bias    = payload["item_bias"]
            self._user_factors = payload["user_factors"]
            self._item_factors = payload["item_factors"]
        self._trained = True

    @staticmethod
    def _build_interactions(patients: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
        re = RuleEngine()
        rows = []
        for p in patients:
            pid = p["patient_id"]
            hits = set(re.recommend_names(p))
            for s in SCREENING_NAMES:
                rows.append((pid, s, 1.0 if s in hits else 0.0))
        return rows

    def fit(self, patients: list[dict[str, Any]]) -> dict:
        """Train SVD (n_factors=20, n_epochs=20) with 5-fold CV; save model."""
        import joblib
        import pandas as pd
        from surprise import SVD, Dataset, Reader
        from surprise.model_selection import cross_validate

        rows = self._build_interactions(patients)
        df = pd.DataFrame(rows, columns=["userID", "itemID", "rating"])
        reader = Reader(rating_scale=(0, 1))
        data = Dataset.load_from_df(df, reader)

        algo = SVD(n_factors=20, n_epochs=20, verbose=False)
        cv_results = cross_validate(algo, data, measures=["RMSE", "MAE"], cv=5, verbose=True)

        trainset = data.build_full_trainset()
        algo.fit(trainset)

        # Extract raw arrays — no surprise objects in the saved file
        self._global_mean = float(trainset.global_mean)
        self._user_bias = {
            trainset.to_raw_uid(u): float(algo.bu[u])
            for u in range(trainset.n_users)
        }
        self._item_bias = {
            trainset.to_raw_iid(i): float(algo.bi[i])
            for i in range(trainset.n_items)
        }
        self._user_factors = {
            trainset.to_raw_uid(u): algo.pu[u].copy()
            for u in range(trainset.n_users)
        }
        self._item_factors = {
            trainset.to_raw_iid(i): algo.qi[i].copy()
            for i in range(trainset.n_items)
        }
        self._trained = True

        payload = {
            "global_mean":   self._global_mean,
            "user_bias":     self._user_bias,
            "item_bias":     self._item_bias,
            "user_factors":  self._user_factors,
            "item_factors":  self._item_factors,
        }
        joblib.dump(payload, self._MODEL_PATH)
        print(f"[CollaborativeFilter] model saved to {self._MODEL_PATH}")

        # Write a sidecar manifest for provenance / lineage tracking.
        try:
            from engine.model_manifest import update_manifest
            update_manifest(
                model_path=self._MODEL_PATH,
                n_users=trainset.n_users,
                n_items=trainset.n_items,
                n_factors=20,
                n_epochs=20,
                cv_rmse_mean=float(np.mean(cv_results["test_rmse"])),
                cv_mae_mean=float(np.mean(cv_results["test_mae"])),
                training_rows=len(rows),
            )
        except Exception as e:
            print(f"[CollaborativeFilter] manifest update skipped: {e}")
        return cv_results

    @classmethod
    def load(cls) -> "CollaborativeFilter":
        import joblib
        return cls(joblib.load(cls._MODEL_PATH))

    def predict(self, patient_id: str, screening_name: str) -> float:
        """Return estimated interaction rating in [0, 1]."""
        if not self._trained:
            raise RuntimeError("CollaborativeFilter not trained. Call fit() first.")
        mu = self._global_mean
        bu = self._user_bias.get(patient_id, 0.0)
        bi = self._item_bias.get(screening_name, 0.0)
        pu = self._user_factors.get(patient_id)
        qi = self._item_factors.get(screening_name)
        dot = float(np.dot(pu, qi)) if pu is not None and qi is not None else 0.0
        return float(np.clip(mu + bu + bi + dot, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 4. Hybrid Recommender
# ---------------------------------------------------------------------------

def _ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    def dcg(items: list[str]) -> float:
        return sum(
            (1.0 if items[i] in relevant else 0.0) / math.log2(i + 2)
            for i in range(min(k, len(items)))
        )
    ideal = list(relevant) + [s for s in SCREENING_NAMES if s not in relevant]
    idcg = dcg(ideal)
    return dcg(ranked) / idcg if idcg > 0 else 0.0


class HybridRecommender:
    """
    Blends RuleEngine (alpha), CollaborativeFilter (beta), and ContentBasedFilter (gamma).
    Call grid_search_weights() to find optimal blend on a held-out validation split.
    """

    def __init__(
        self,
        alpha: float = 0.6,
        beta: float = 0.0,
        gamma: float = 0.4,
        cf: "CollaborativeFilter | None" = None,
    ) -> None:
        self.alpha = alpha   # rule weight
        self.beta = beta     # collaborative weight
        self.gamma = gamma   # content weight
        self._rule_engine = RuleEngine()
        self._cbf = ContentBasedFilter()
        self._cf = cf

    def recommend(
        self, patient: dict[str, Any], top_k: int = 5
    ) -> list[dict[str, Any]]:
        rule_hits = set(self._rule_engine.recommend_names(patient))
        cbf_scores = dict(self._cbf.score(patient))
        pid = patient.get("patient_id", "")

        blended: dict[str, float] = {}
        for name in SCREENING_NAMES:
            rule_score = 1.0 if name in rule_hits else 0.0
            cbf_score = cbf_scores.get(name, 0.0)
            collab_score = self._cf.predict(pid, name) if self._cf is not None else 0.0
            blended[name] = (
                self.alpha * rule_score
                + self.beta * collab_score
                + self.gamma * cbf_score
            )

        ranked = sorted(blended.items(), key=lambda x: x[1], reverse=True)
        return [
            {
                "screening": name,
                "score": round(score, 4),
                "rule_match": name in rule_hits,
                "source": "hybrid",
            }
            for name, score in ranked[:top_k]
        ]

    @staticmethod
    def grid_search_weights(
        patients: list[dict[str, Any]],
        cf: "CollaborativeFilter",
        val_frac: float = 0.20,
        k: int = 5,
    ) -> tuple[tuple[float, float, float], float]:
        """
        Grid search alpha/beta/gamma (step=0.1, sum=1) on a val_frac holdout.
        Prints and returns ((alpha, beta, gamma), best_ndcg_at_k).
        """
        n_val = max(1, int(len(patients) * val_frac))
        shuffled = patients[:]
        random.seed(42)
        random.shuffle(shuffled)
        val_set = shuffled[:n_val]

        rule_engine = RuleEngine()
        cbf = ContentBasedFilter()

        # Precompute all scores for validation patients once
        val_cache: list[tuple[set[str], dict[str, float], dict[str, float], dict[str, float]]] = []
        for p in val_set:
            pid = p["patient_id"]
            relevant = set(rule_engine.recommend_names(p))
            rule_sc = {s: (1.0 if s in relevant else 0.0) for s in SCREENING_NAMES}
            cbf_sc = dict(cbf.score(p))
            collab_sc = {s: cf.predict(pid, s) for s in SCREENING_NAMES}
            val_cache.append((relevant, rule_sc, cbf_sc, collab_sc))

        steps = [round(i * 0.1, 1) for i in range(11)]
        best_score = -1.0
        best_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)

        for a in steps:
            for b in steps:
                c = round(1.0 - a - b, 10)
                if c < -1e-9 or c > 1.0 + 1e-9:
                    continue
                c = round(max(0.0, min(1.0, c)), 1)

                total = 0.0
                for relevant, rule_sc, cbf_sc, collab_sc in val_cache:
                    blended = {
                        s: a * rule_sc[s] + b * collab_sc[s] + c * cbf_sc[s]
                        for s in SCREENING_NAMES
                    }
                    ranked = sorted(SCREENING_NAMES, key=lambda s: blended[s], reverse=True)
                    total += _ndcg_at_k(ranked, relevant, k)

                avg = total / len(val_cache)
                if avg > best_score:
                    best_score = avg
                    best_weights = (a, b, c)

        print(
            f"[grid_search] best weights — alpha(rule)={best_weights[0]:.2f}  "
            f"beta(collab)={best_weights[1]:.2f}  gamma(content)={best_weights[2]:.2f}  "
            f"NDCG@{k}={best_score:.4f}"
        )
        return best_weights, best_score


# ---------------------------------------------------------------------------
# Quick smoke test / training entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import csv

    _DATA_PATH = os.environ.get(
        "PCRE_PATIENTS_CSV",
        os.path.join(os.path.dirname(__file__), "..", "data", "patients.csv"),
    )

    def _load_patients(path: str) -> list[dict[str, Any]]:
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
        with open(path, newline="") as f:
            return [_cast(r) for r in csv.DictReader(f)]

    patients = _load_patients(_DATA_PATH)
    print(f"Loaded {len(patients)} patients from {_DATA_PATH}\n")

    # --- Train CollaborativeFilter ---
    print("=== Training CollaborativeFilter (SVD) ===")
    cf = CollaborativeFilter()
    cf.fit(patients)

    # --- Grid search hybrid weights ---
    print("\n=== Grid-searching HybridRecommender weights ===")
    (best_alpha, best_beta, best_gamma), best_ndcg = HybridRecommender.grid_search_weights(
        patients, cf, val_frac=0.20, k=5
    )

    # --- Smoke test with optimal weights ---
    sample = {
        "patient_id": "P00001",
        "age": 58,
        "sex": "F",
        "bmi": 31.5,
        "smoker": 1,
        "diabetes": 0,
        "hypertension": 1,
        "family_history_cancer": 1,
        "last_checkup_years": 3.0,
    }

    print("\n=== Rule Engine ===")
    for r in RuleEngine().recommend(sample):
        print(f"  {r['screening']:25s}  conf={r['confidence']}")

    print("\n=== Content-Based Filter (top 5) ===")
    for r in ContentBasedFilter().recommend(sample, top_k=5):
        print(f"  {r['screening']:25s}  score={r['confidence']:.4f}")

    print("\n=== Collaborative Filter (top 5) ===")
    collab_scores = [(s, cf.predict(sample["patient_id"], s)) for s in SCREENING_NAMES]
    collab_scores.sort(key=lambda x: x[1], reverse=True)
    for name, score in collab_scores[:5]:
        print(f"  {name:25s}  est={score:.4f}")

    print(f"\n=== Hybrid (alpha={best_alpha}, beta={best_beta}, gamma={best_gamma}) top 5 ===")
    hybrid = HybridRecommender(alpha=best_alpha, beta=best_beta, gamma=best_gamma, cf=cf)
    for r in hybrid.recommend(sample, top_k=5):
        tag = "*" if r["rule_match"] else " "
        print(f"  {tag}{r['screening']:24s}  score={r['score']:.4f}")
