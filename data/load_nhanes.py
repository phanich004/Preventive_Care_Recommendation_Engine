"""
Download NHANES 2017–2018 XPT files and assemble a patient table matching the
project schema.

Source: CDC NCHS — https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/
License: public domain (U.S. government work)

Tables used (joined on SEQN):
  DEMO_J  — demographics: age (RIDAGEYR), sex (RIAGENDR)
  BMX_J   — body measures: BMI (BMXBMI)                       [measured]
  SMQ_J   — smoking:       ever smoked 100 cigs (SMQ020)      [self-report]
  DIQ_J   — diabetes:      ever told has diabetes (DIQ010)    [self-report]
  BPQ_J   — blood pressure: ever told has high BP (BPQ020)    [self-report]
  MCQ_J   — medical cond'ns: close relative had cancer (MCQ230A…D)
  HUQ_J   — health-care utilization: time since last HC visit (HUQ051)

Schema mapping (output CSV → NHANES source):
  patient_id              <- "N" + SEQN
  age                     <- RIDAGEYR
  sex                     <- RIAGENDR (1=M, 2=F) -> "M"/"F"
  bmi                     <- BMXBMI  (measured)
  smoker                  <- SMQ020 == 1 (ever smoked >=100 cigs) -> 1 else 0
  diabetes                <- DIQ010 == 1 -> 1 else 0 (2=no, 3=borderline, 7/9/.=no)
  hypertension            <- BPQ020 == 1 -> 1 else 0
  family_history_cancer   <- any of MCQ230A-D ∈ valid cancer codes -> 1 else 0
  last_checkup_years      <- HUQ051 bucket midpoint (see _huq051_to_years)

Output: data/patients_nhanes.csv
Row scope: adults (age >= 18) with non-null BMI.
"""

from __future__ import annotations

import os
import urllib.request

import pandas as pd

_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
_TABLES = {
    "DEMO_J": ["SEQN", "RIDAGEYR", "RIAGENDR"],
    "BMX_J":  ["SEQN", "BMXBMI"],
    "SMQ_J":  ["SEQN", "SMQ020"],
    "DIQ_J":  ["SEQN", "DIQ010"],
    "BPQ_J":  ["SEQN", "BPQ020"],
    "MCQ_J":  ["SEQN", "MCQ230A", "MCQ230B", "MCQ230C"],
    "HUQ_J":  ["SEQN", "HUQ051"],
}

_HERE    = os.path.dirname(os.path.abspath(__file__))
_CACHE   = os.path.join(_HERE, "nhanes_cache")
_OUT_CSV = os.path.join(_HERE, "patients_nhanes.csv")


# ---------------------------------------------------------------------------
# Download + cache
# ---------------------------------------------------------------------------
def _download_xpt(table: str) -> str:
    os.makedirs(_CACHE, exist_ok=True)
    local = os.path.join(_CACHE, f"{table}.XPT")
    if os.path.exists(local) and os.path.getsize(local) > 0:
        return local
    url = f"{_BASE}/{table}.xpt"
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "PCRE-NHANES-loader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    # XPT files start with "HEADER RECORD" — catch HTML 404 pages that return 200
    if not data.startswith(b"HEADER RECORD"):
        raise RuntimeError(
            f"{url} did not return an XPT file (got {len(data)} bytes; "
            f"starts with {data[:40]!r}). CDC may have moved the file."
        )
    with open(local, "wb") as f:
        f.write(data)
    return local


def _load_table(table: str, cols: list[str]) -> pd.DataFrame:
    path = _download_xpt(table)
    df = pd.read_sas(path, format="xport", encoding="utf-8")
    # NHANES column names are already uppercase
    keep = [c for c in cols if c in df.columns]
    missing = set(cols) - set(keep)
    if missing:
        print(f"  [warn] {table}: columns missing from file: {missing}")
    return df[keep]


# ---------------------------------------------------------------------------
# Field mappers
# ---------------------------------------------------------------------------
def _sex(v) -> str | None:
    if v == 1:
        return "M"
    if v == 2:
        return "F"
    return None


def _yes_no(v) -> int:
    """NHANES convention: 1=yes, 2=no, 7=refused, 9=don't know, .=missing.
    Everything except 1 maps to 0."""
    return 1 if v == 1 else 0


# MCQ230A-D: "what kind of cancer?" — codes 10–69 are actual cancer types.
# 66 = "not told by doctor", 77/99 = refused/DK, . = missing.
# If any of A-D is a real cancer code, family history is positive.
def _fhx_cancer(row: pd.Series) -> int:
    for col in ("MCQ230A", "MCQ230B", "MCQ230C"):
        v = row.get(col)
        if pd.notna(v) and 10 <= v <= 69:
            return 1
    return 0


# HUQ051 — time since last routine health-care visit:
#   1=<=6mo, 2=6mo-1y, 3=1-2y, 4=2-5y, 5=>=5y, 6=never, 77/99=refused/DK
_HUQ051_MIDPOINT = {1: 0.25, 2: 0.75, 3: 1.5, 4: 3.5, 5: 6.0, 6: 10.0}


def _last_checkup_years(v) -> float:
    return _HUQ051_MIDPOINT.get(int(v), 2.0) if pd.notna(v) else 2.0


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def build() -> pd.DataFrame:
    frames = {}
    for table, cols in _TABLES.items():
        print(f"[NHANES] {table}")
        frames[table] = _load_table(table, cols)

    df = frames["DEMO_J"]
    for table in ("BMX_J", "SMQ_J", "DIQ_J", "BPQ_J", "MCQ_J", "HUQ_J"):
        df = df.merge(frames[table], on="SEQN", how="left")

    # Adults with a measured BMI
    df = df[df["RIDAGEYR"] >= 18].copy()
    df = df[df["BMXBMI"].notna()].copy()

    out = pd.DataFrame({
        "patient_id":            df["SEQN"].astype(int).apply(lambda s: f"N{s}"),
        "age":                   df["RIDAGEYR"].astype(int),
        "sex":                   df["RIAGENDR"].apply(_sex),
        "bmi":                   df["BMXBMI"].astype(float).round(1),
        "smoker":                df["SMQ020"].apply(_yes_no),
        "diabetes":              df["DIQ010"].apply(_yes_no),
        "hypertension":          df["BPQ020"].apply(_yes_no),
        "family_history_cancer": df.apply(_fhx_cancer, axis=1),
        "last_checkup_years":    df["HUQ051"].apply(_last_checkup_years).round(2),
    })

    out = out[out["sex"].notna()].copy()
    out = out.reset_index(drop=True)
    return out


def main() -> None:
    df = build()
    df.to_csv(_OUT_CSV, index=False)

    print(f"\n[NHANES] wrote {len(df)} rows → {_OUT_CSV}")
    print("\nSummary:")
    print(f"  age:           mean={df['age'].mean():.1f}  "
          f"range=[{df['age'].min()}, {df['age'].max()}]")
    print(f"  bmi:           mean={df['bmi'].mean():.1f}  "
          f"range=[{df['bmi'].min():.1f}, {df['bmi'].max():.1f}]")
    print(f"  sex:           M={ (df['sex']=='M').sum()}  F={(df['sex']=='F').sum()}")
    for col in ("smoker", "diabetes", "hypertension", "family_history_cancer"):
        rate = df[col].mean()
        print(f"  {col:22s} positive={df[col].sum()}  ({rate:.1%})")
    print(f"  last_checkup_years: mean={df['last_checkup_years'].mean():.2f}")


if __name__ == "__main__":
    main()
