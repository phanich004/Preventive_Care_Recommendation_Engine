"""
LLM grounding-evaluation harness for GuidelineRAG.explain().

For each (patient, screening) pair we call explain() and compute:

  - retrieval_coverage : fraction of non-trivial content words in the LLM
                         answer that also appear in the retrieved chunks
                         (1.0 = fully grounded; < 0.5 = likely hallucinated).
  - verdict_correct    : does the answer say "eligible / meets criteria" when
                         the rule engine also says yes (and vice versa)?
  - cites_threshold    : does the answer quote a numeric threshold that
                         appears in the retrieved excerpts?
  - latency_s          : wall-clock seconds per call.

Run:
  python -m engine.eval_rag                              # default 12 samples
  python -m engine.eval_rag --n 50 --seed 7
  python -m engine.eval_rag --csv data/patients_nhanes.csv

Requires Ollama running with the configured model (default llama3.2).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.rag import GuidelineRAG
from engine.recommender import SCREENING_NAMES, RuleEngine

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "and", "or", "to", "for", "with", "on", "in", "at", "by", "as",
    "this", "that", "these", "those", "it", "its", "their", "they", "them",
    "not", "no", "yes", "do", "does", "did", "has", "have", "had",
    "patient", "patients", "screening", "screenings", "should", "would",
    "based", "only", "criteria", "criterion", "meets", "meet", "eligible",
    "specified", "according", "therefore", "may", "however",
}

_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_NUM_RE  = re.compile(r"\b\d{1,3}(?:[.,]\d+)?\b")


def _content_tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def _numeric_tokens(text: str) -> set[str]:
    return set(_NUM_RE.findall(text))


def _verdict_from_text(text: str) -> bool | None:
    """Heuristic: True if text asserts eligibility, False if it denies, None if unclear."""
    lo = text.lower()
    neg = any(p in lo for p in [
        "not eligible", "does not meet", "doesn't meet", "not recommended",
        "ineligible", "not apply", "not applicable", "fails the criteri",
        "not a candidate",
    ])
    pos = any(p in lo for p in [
        "eligible", "meets the criteri", "is recommended", "should be screened",
        "should undergo", "qualifies", "candidate for",
    ])
    if neg and not pos:
        return False
    if pos and not neg:
        return True
    return None


def _load_patients(path: str) -> list[dict[str, Any]]:
    def cast(row: dict) -> dict:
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
        return [cast(r) for r in csv.DictReader(f)]


def _sample_pairs(
    patients: list[dict], rag: GuidelineRAG, n: int, seed: int
) -> list[tuple[dict, str]]:
    rng = random.Random(seed)
    pairs = []
    while len(pairs) < n:
        p = rng.choice(patients)
        s = rng.choice(SCREENING_NAMES)
        pairs.append((p, s))
    return pairs


def evaluate(
    patients_csv: str,
    n: int = 12,
    seed: int = 42,
    min_coverage: float = 0.30,
) -> dict[str, float]:
    patients = _load_patients(patients_csv)
    rag = GuidelineRAG()
    rule_engine = RuleEngine()
    pairs = _sample_pairs(patients, rag, n, seed)

    print(f"\nEvaluating {n} (patient, screening) pairs from {patients_csv}\n")
    header = f"{'#':>2}  {'patient':>8}  {'screening':<22}  {'cov':>5}  {'verdict':>7}  {'nums':>4}  {'lat':>5}"
    print(header)
    print("-" * len(header))

    rows = []
    for i, (patient, screening) in enumerate(pairs, start=1):
        t0 = time.time()
        try:
            result = rag.explain(patient, screening)
        except Exception as e:
            print(f"{i:>2}  {patient['patient_id']:>8}  {screening:<22}  ERROR: {e}")
            continue
        dt = time.time() - t0

        answer = result["explanation"]
        ctx_chunks = [c["text"] for c in rag.retrieve(
            f"{screening} {rag._patient_summary(patient)}",
            k=3, screening_filter=screening,
        )]
        ctx_text = "\n".join(ctx_chunks)
        ctx_words = _content_tokens(ctx_text)
        ctx_nums  = _numeric_tokens(ctx_text)
        ans_words = _content_tokens(answer)
        ans_nums  = _numeric_tokens(answer)

        cov = len(ans_words & ctx_words) / len(ans_words) if ans_words else 0.0
        nums_cited = len(ans_nums & ctx_nums)
        truth = screening in set(rule_engine.recommend_names(patient))
        said  = _verdict_from_text(answer)
        verdict_ok = (said == truth) if said is not None else None

        v_s = "—" if verdict_ok is None else ("OK" if verdict_ok else "WRONG")
        print(
            f"{i:>2}  {patient['patient_id']:>8}  {screening:<22}  "
            f"{cov:>5.2f}  {v_s:>7}  {nums_cited:>4}  {dt:>4.1f}s"
        )

        rows.append({
            "coverage": cov,
            "verdict_ok": verdict_ok,
            "nums_cited": nums_cited,
            "latency": dt,
        })

    # -----------------------------------------------------------------------
    # Aggregate
    # -----------------------------------------------------------------------
    n_ok  = len(rows)
    mean  = lambda xs: sum(xs) / len(xs) if xs else 0.0
    covs  = [r["coverage"] for r in rows]
    lats  = [r["latency"]  for r in rows]
    verdicts = [r["verdict_ok"] for r in rows if r["verdict_ok"] is not None]
    grounded = sum(1 for c in covs if c >= min_coverage)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  samples                      : {n_ok}")
    print(f"  mean retrieval coverage      : {mean(covs):.3f}")
    print(f"  grounded (cov >= {min_coverage})        : {grounded}/{n_ok} ({grounded/n_ok:.0%})")
    if verdicts:
        print(f"  verdict agreement with rule  : {sum(verdicts)}/{len(verdicts)} "
              f"({sum(verdicts)/len(verdicts):.0%})")
    else:
        print("  verdict agreement with rule  : — (no parseable verdicts)")
    print(f"  mean latency                 : {mean(lats):.2f}s")
    print()

    return {
        "mean_coverage":    mean(covs),
        "grounded_fraction": grounded / n_ok if n_ok else 0.0,
        "verdict_accuracy": (sum(verdicts) / len(verdicts)) if verdicts else None,
        "mean_latency_s":   mean(lats),
        "n":                n_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.environ.get("PCRE_PATIENTS_CSV", "data/patients.csv"))
    ap.add_argument("--n",   type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-coverage", type=float, default=0.30)
    args = ap.parse_args()
    evaluate(args.csv, n=args.n, seed=args.seed, min_coverage=args.min_coverage)


if __name__ == "__main__":
    main()
