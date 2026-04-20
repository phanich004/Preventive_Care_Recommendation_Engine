"""
Model lineage manifest — engine/models.json.

Every SVD training run appends a record to this file so we can answer:
  - which model file came from which training data
  - what CV metrics did it achieve
  - when was it trained, on how many rows, with what hyper-params

Schema:
{
  "current": "<relative-path-of-latest-model>",
  "history": [
    {
      "model_path":   "engine/svd_model.nhanes.pkl",
      "created_at":   "2026-04-20T18:12:31Z",
      "training_data": "data/patients_nhanes.csv",
      "training_data_sha256": "…",
      "training_rows": 54340,
      "n_users": 5434,
      "n_items": 10,
      "hyperparams": {"n_factors": 20, "n_epochs": 20},
      "metrics":     {"cv_rmse": 0.3884, "cv_mae": 0.3132}
    },
    …
  ]
}
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_MANIFEST_PATH = os.path.join(_HERE, "models.json")


def _relpath(path: str) -> str:
    try:
        return os.path.relpath(path, _PROJECT_ROOT)
    except ValueError:
        return path


def _sha256(path: str, max_bytes: int = 8 * 1024 * 1024) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    read = 0
    with open(path, "rb") as f:
        while chunk := f.read(131072):
            h.update(chunk)
            read += len(chunk)
            if read >= max_bytes:
                break
    return h.hexdigest()


def _load() -> dict:
    if not os.path.exists(_MANIFEST_PATH):
        return {"current": None, "history": []}
    try:
        with open(_MANIFEST_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"current": None, "history": []}


def _save(manifest: dict) -> None:
    with open(_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def update_manifest(
    model_path: str,
    n_users: int,
    n_items: int,
    n_factors: int,
    n_epochs: int,
    cv_rmse_mean: float,
    cv_mae_mean: float,
    training_rows: int,
    training_data_path: str | None = None,
) -> dict:
    if training_data_path is None:
        training_data_path = os.environ.get("PCRE_PATIENTS_CSV", "data/patients.csv")

    record = {
        "model_path":            _relpath(model_path),
        "created_at":            _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "training_data":         _relpath(training_data_path),
        "training_data_sha256":  _sha256(training_data_path),
        "training_rows":         int(training_rows),
        "n_users":               int(n_users),
        "n_items":               int(n_items),
        "hyperparams":           {"n_factors": int(n_factors), "n_epochs": int(n_epochs)},
        "metrics":               {"cv_rmse": round(float(cv_rmse_mean), 4),
                                  "cv_mae":  round(float(cv_mae_mean), 4)},
    }

    manifest = _load()
    manifest["current"] = record["model_path"]
    manifest.setdefault("history", []).insert(0, record)
    # Keep the last 20 training runs
    manifest["history"] = manifest["history"][:20]
    _save(manifest)
    print(f"[manifest] {_MANIFEST_PATH} <- {record['model_path']}  "
          f"rmse={record['metrics']['cv_rmse']}")
    return record


def get_current() -> dict | None:
    m = _load()
    if not m.get("current"):
        return None
    for r in m.get("history", []):
        if r.get("model_path") == m["current"]:
            return r
    return None


def get_history() -> list[dict]:
    return _load().get("history", [])


if __name__ == "__main__":
    cur = get_current()
    if cur:
        print(json.dumps(cur, indent=2))
    else:
        print("No current model in manifest.")
