# PCRE — Preventive Care Recommender Engine

A hybrid rule-based + collaborative-filtering + content-based recommender that
surfaces USPSTF preventive-care screenings for adult patients, with
local-LLM RAG explanations grounded in full guideline text, a Dash clinic UI
for end-to-end patient CRUD, and a hardened FastAPI service.

- **Data**: 5,434 real adults from NHANES 2017–2018 (falls back to 5,000
  synthetic patients for CI / dev). Persisted in a SQLite store.
- **Screenings**: 12 USPSTF recommendations (mammography, colorectal, lung,
  diabetes, hypertension, depression, osteoporosis, cervical, cholesterol,
  obesity counseling, abdominal aortic aneurysm, tobacco cessation).
- **API**: FastAPI (v0.3.0) with rate limiting, JSON logs, request IDs,
  opt-in API-key auth, Prometheus `/metrics`, and explanation caching.
- **UI**: Dash dashboard — add patient (name hashed on arrival), paginated
  roster with delete, searchable picker, live α/β/γ weight tuning,
  rule-match badges, USPSTF grade chips, markdown RAG output, CSV export.
- **Offline, local LLM**: Ollama (llama3.2) — no third-party calls.
- **Prod packaging**: Gunicorn + Uvicorn workers, non-root Docker images,
  container healthchecks, `no-new-privileges` hardening.

## Architecture

```
                ┌──────────────────────────────┐
                │   USPSTF guidelines (13 MD)  │
                └──────────────┬───────────────┘
                               │  sentence-transformers
                               ▼
                    ┌─────────────────────┐
                    │    ChromaDB index   │   (81 chunks, persistent)
                    └──────────┬──────────┘
                               │ top-k retrieval
 ┌──────────────┐              ▼
 │  SQLite      │    ┌────────────────────────┐     ┌──────────────┐
 │  patients.db │──▶ │ Hybrid recommender     │ ──▶ │ Ollama (LLM) │
 │  (HMAC name  │    │  ├─ RuleEngine    (α)  │     └──────────────┘
 │   hashes)    │    │  ├─ CollabFilter  (β)  │
 └──────────────┘    │  └─ ContentFilter (γ)  │
      ▲              └───────────┬────────────┘
 SVD model ──────────────────────┤
      │       ┌──────────────────┴────────────────┐
      │       ▼                                   ▼
      │  ┌────────────┐                    ┌────────────┐
      └──│  FastAPI   │ ◀──── HTTP ──────▶ │ Dash UI    │
         │  :8000     │                    │  :8050     │
         └────────────┘                    └────────────┘
```

## Features

### Patient CRUD (clinic-ready)

The dashboard exposes a full patient lifecycle:

- **Add patient** — name is hashed with HMAC-SHA256 on arrival and only the
  digest is persisted. Plaintext never touches disk. Clinical fields
  (age, sex, BMI, smoker, diabetes, hypertension, family history of cancer,
  years since last checkup) are validated and stored.
- **View roster** — paginated list (20/page) with total count, created-at,
  and per-row delete buttons.
- **Delete** — removes the row from SQLite and from the picker immediately.
- **Recommend / Explain** — pick any patient from the roster, tune α/β/γ
  live, see rule-match badges, USPSTF grade chips, and RAG explanation.

### Hybrid recommender — what α, β, γ mean

Final score per screening:

```
score = α · rule + β · collab + γ · content
```

| weight | signal | what it is |
|---|---|---|
| **α = 0.6** | `RuleEngine` | USPSTF rules — 1.0 if the rule fires for this patient, else 0. |
| **β = 0.1** | `CollaborativeFilter` (SVD) | matrix-factorization over patient–screening history; catches peer-pattern signals. |
| **γ = 0.4** | `ContentBasedFilter` | cosine similarity between the patient's feature vector and each screening's risk-profile prototype. |

Defaults come from a grid search on a val holdout (step 0.1, sum = 1) that
maximized nDCG@5 — see `HybridRecommender.grid_search_weights` in
`engine/recommender.py`. The UI sliders and the `/recommend` API both accept
custom weights per request.

- α↑ → trust the rulebook more
- β↑ → trust peer patterns more
- γ↑ → smoother ranking based on risk-profile similarity

### Production hardening

- **WSGI/ASGI**: `gunicorn` with `UvicornWorker` for the API; `gunicorn`
  (gthread) for the Dash WSGI app. No Flask/Werkzeug dev server in prod.
- **API-key auth** (opt-in): set `PCRE_API_KEY` and `/recommend`, `/explain`,
  `POST /patients`, `DELETE /patients/{pid}` all require the `x-api-key`
  header. When unset, auth is off (frictionless dev).
- **Rate limiting**: `slowapi` on `/explain` (10/min default), `/recommend`
  (60/min).
- **Observability**: Prometheus counters, histograms, and gauges on
  `/metrics` (requests, latency, explain cache size).
- **Docker**: non-root user (uid 10001/10002), `HEALTHCHECK` on both images,
  `security_opt: no-new-privileges`, `depends_on: service_healthy` ordering.

## Quick start (local)

```bash
# 1. Install
pip install -r requirements.txt

# 2. (Optional) load NHANES data; otherwise ships with synthetic patients.csv
python -m data.load_nhanes                      # writes data/patients_nhanes.csv
export PCRE_PATIENTS_CSV=data/patients_nhanes.csv
export PCRE_SVD_MODEL=engine/svd_model.nhanes.pkl

# 3. Pull the local LLM
ollama pull llama3.2

# 4. Index guidelines (writes engine/chroma_db/)
python -m engine.rag --index

# 5. Run the API and UI
uvicorn api.main:app --port 8000 &
python -m dashboard.app                         # → http://localhost:8050
```

On first run, the SQLite store at `data/pcre.db` is auto-bootstrapped from
the active patient CSV.

## Quick start (Docker)

```bash
docker compose up                               # ollama + api + dashboard
# open http://localhost:8050
```

The compose file pulls `llama3.2` on first boot, persists the ChromaDB
volume across restarts, and waits for each container to pass its
healthcheck before starting dependents.

## Production-ish local (gunicorn + API key)

```bash
export PCRE_PATIENTS_CSV=data/patients.csv
export PCRE_SVD_MODEL=engine/svd_model.pkl
export PCRE_API_KEY=dev-secret                  # turns on x-api-key gate

gunicorn api.main:app --bind 0.0.0.0:8000 \
  --workers 2 --worker-class uvicorn.workers.UvicornWorker &

gunicorn dashboard.app:server --bind 0.0.0.0:8050 \
  --workers 2 --threads 4 &
```

## Evaluation

Per-screening hybrid model on NHANES 2017–2018 adults (5,434):

| Metric           | Value |
|------------------|-------|
| Precision@3      | 0.966 |
| Recall@3         | 0.659 |
| nDCG@5           | 0.935 |
| CV RMSE (SVD)    | 0.388 |
| RAG grounding coverage | 0.75 |
| Rule-vs-LLM verdict agreement | 1.00 |
| Mean explanation latency | 3.9 s |

Numbers for the shipped synthetic corpus are within 0.5 pp of these. Re-run
with:

```bash
python -m engine.evaluate                       # ranking metrics
python -m engine.eval_rag --n 50 --seed 7       # grounding / verdict eval
```

## REST API

All responses include an `x-request-id` header; errors use a uniform
envelope. Endpoints tagged **auth** require `x-api-key` when `PCRE_API_KEY`
is set.

| Method   | Path                   | Purpose                                                      |
|----------|------------------------|--------------------------------------------------------------|
| `GET`    | `/health`              | service status + model manifest (open)                       |
| `GET`    | `/screenings`          | list of supported screening names (open)                     |
| `GET`    | `/metrics`             | Prometheus exposition (counters, latency, cache stats)       |
| `GET`    | `/patients`            | paginated list (`limit`, `offset`, `order`)                  |
| `GET`    | `/patients/{pid}`      | look up a patient                                            |
| `POST`   | `/patients`            | create patient (name is hashed server-side) — **auth**       |
| `DELETE` | `/patients/{pid}`      | delete patient — **auth**                                    |
| `POST`   | `/recommend`           | top-k hybrid recommendations, α/β/γ tunable — **auth**       |
| `POST`   | `/explain`             | RAG explanation for (patient, screening), rate-limited — **auth** |

Create a patient:

```bash
curl -X POST localhost:8000/patients \
  -H "content-type: application/json" \
  -H "x-api-key: dev-secret" \
  -d '{"name":"Jane Doe","age":62,"sex":"F","bmi":31.4,
        "smoker":1,"diabetes":0,"hypertension":1,
        "family_history_cancer":1,"last_checkup_years":3.0}'
# → 201 {"patient_id":"P05001", ...}   (name never returned, never stored)
```

Recommend:

```bash
curl -s localhost:8000/recommend \
  -H "content-type: application/json" \
  -H "x-api-key: dev-secret" \
  -d '{"patient":{"patient_id":"P00042","age":62,"sex":"F","bmi":31.4,
                   "smoker":1,"diabetes":0,"hypertension":1,
                   "family_history_cancer":1,"last_checkup_years":3.0},
        "top_k":5,
        "alpha":0.7,"beta":0.0,"gamma":0.3}'
```

Interactive docs: `http://localhost:8000/docs`.

## Storage & privacy

Patients are stored in **SQLite** (`data/pcre.db`, WAL mode) with this
schema:

```
patients(patient_id TEXT PK, name_hash TEXT, age, sex, bmi, smoker,
         diabetes, hypertension, family_history_cancer,
         last_checkup_years, created_at)
```

- `name_hash` is `HMAC-SHA256(PCRE_NAME_SALT, normalised_name)`.
  One-way. Case- and whitespace-normalized so duplicates can still be
  detected, but the plaintext name is unrecoverable.
- Patient IDs auto-increment as `P00001`, `P00002`, …
- On first use the DB is bootstrapped from `PCRE_PATIENTS_CSV` so existing
  synthetic / NHANES rows are available without an explicit migration step.

**Set `PCRE_NAME_SALT` to a strong secret in any real deployment** — the
default value is `pcre-default-dev-salt` and is only safe for local dev.

## Configuration

| Environment variable | Default | Purpose |
|----------------------|---------|---------|
| `PCRE_PATIENTS_CSV`  | `data/patients.csv` | patient corpus (CSV bootstrap source) |
| `PCRE_DB_PATH`       | `data/pcre.db` | SQLite file |
| `PCRE_NAME_SALT`     | `pcre-default-dev-salt` | HMAC key for name hashing — **override in prod** |
| `PCRE_SVD_MODEL`     | `engine/svd_model.pkl` | collaborative filter pickle |
| `PCRE_API_KEY`       | _(unset → auth off)_ | required `x-api-key` for write ops + recommend + explain |
| `PCRE_OLLAMA_HOST`   | _(local daemon)_ | Ollama base URL (for Docker) |
| `PCRE_OLLAMA_MODEL`  | `llama3.2` | LLM for explanations |
| `PCRE_EXPLAIN_CACHE_SIZE` | `512` | LRU cache capacity |
| `PCRE_EXPLAIN_RATE`  | `10/minute` | slowapi rate limit on `/explain` |
| `PCRE_CORS_ORIGINS`  | `*` | CORS allow-list for the API |
| `PCRE_LOG_LEVEL`     | `INFO` | stdlib logging level |

## Data sources

- **NHANES 2017–2018** — public-domain CDC survey. Tables DEMO_J, BMX_J,
  SMQ_J, DIQ_J, BPQ_J, MCQ_J, HUQ_J. Merged by `SEQN` into one adult-level
  row per respondent.
- **USPSTF guidelines** — human-authored markdown in `engine/guidelines/`,
  one file per screening, chunked and embedded by sentence-transformers
  (`all-MiniLM-L6-v2`).

No PHI. NHANES is de-identified and released for public use.

## Development

```bash
pytest -q                                       # 66 tests
ruff check .                                    # lint
docker compose config --quiet                   # validate compose
```

Test coverage:

- `test_rules.py` — USPSTF rule engine
- `test_recommender.py` — CF, content-based, hybrid, grid search
- `test_api.py` — health, screenings, patient CRUD, recommend, explain,
  validation, metrics
- `test_patients_db.py` — SQLite store: hash determinism + one-way,
  add/get/list/delete, pagination, sequential IDs, plaintext-never-persisted
- `test_explain_cache.py` — persistent LRU cache
- `test_nhanes_loader.py` — NHANES CSV merge

CI runs ruff + pytest on every push; see `.github/workflows/ci.yml`.

## Repository layout

```
PCRE/
├── api/
│   └── main.py               FastAPI service (CRUD, auth, metrics, RAG)
├── dashboard/
│   ├── app.py                Dash UI (add / roster / delete / recommend)
│   └── assets/style.css
├── data/
│   ├── db.py                 SQLite patient store + HMAC name hashing
│   ├── load_nhanes.py        NHANES loader
│   └── patients.csv          bootstrap data
├── engine/
│   ├── recommender.py        rule + CF + content-based + hybrid
│   ├── rag.py                ChromaDB-backed RAG + Ollama client
│   ├── eval_rag.py           grounding / verdict evaluator
│   ├── evaluate.py           ranking-metrics evaluator
│   ├── explain_cache.py      persistent LRU cache
│   ├── model_manifest.py     SVD model lineage
│   └── guidelines/           13 USPSTF markdown files
├── tests/                    pytest suite (66 tests)
├── Dockerfile.api            gunicorn + uvicorn, non-root, healthcheck
├── Dockerfile.dashboard      gunicorn, non-root, healthcheck
├── docker-compose.yml        ollama + api + dashboard, healthcheck-gated
└── requirements.txt
```

## License & disclaimer

This is a research / educational project. Recommendations are derived from
published USPSTF guidelines but must not be used as clinical advice; any
deployment in a care setting requires independent clinical validation.
