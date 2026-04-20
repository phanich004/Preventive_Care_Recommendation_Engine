"""
FastAPI service exposing the preventive-care recommender.

Endpoints:
  GET  /health                 -> service + component status
  GET  /screenings             -> list of supported screenings
  GET  /patients/{pid}         -> look up a patient from the CSV
  POST /recommend              -> top-k hybrid recommendations for a patient
  POST /explain                -> RAG-grounded explanation for a (patient, screening)

Run:
  uvicorn api.main:app --reload --port 8000
Docs:
  http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data import db as patientdb  # noqa: E402
from engine.recommender import (  # noqa: E402
    SCREENING_NAMES,
    CollaborativeFilter,
    HybridRecommender,
)

_DATA_PATH = os.environ.get(
    "PCRE_PATIENTS_CSV",
    os.path.join(os.path.dirname(__file__), "..", "data", "patients.csv"),
)
_SVD_PATH = os.environ.get(
    "PCRE_SVD_MODEL",
    os.path.join(os.path.dirname(__file__), "..", "engine", "svd_model.pkl"),
)


# ---------------------------------------------------------------------------
# Structured JSON logging
# ---------------------------------------------------------------------------
class JSONLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        import json
        payload = {
            "ts":      self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level":   record.levelname,
            "logger":  record.name,
            "msg":     record.getMessage(),
        }
        for k in ("request_id", "path", "method", "status", "latency_ms"):
            v = getattr(record, k, None)
            if v is not None:
                payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _configure_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    h = logging.StreamHandler()
    h.setFormatter(JSONLogFormatter())
    root.addHandler(h)
    root.setLevel(os.environ.get("PCRE_LOG_LEVEL", "INFO"))
    # Silence uvicorn's duplicate access log (we emit our own)
    logging.getLogger("uvicorn.access").disabled = True
    return logging.getLogger("pcre.api")


log = _configure_logging()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class Patient(BaseModel):
    patient_id: str = Field(..., examples=["P00042"])
    age: int = Field(..., ge=0, le=120)
    sex: str = Field(..., pattern="^[MF]$")
    bmi: float = Field(..., ge=10, le=80)
    smoker: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    hypertension: int = Field(..., ge=0, le=1)
    family_history_cancer: int = Field(..., ge=0, le=1)
    last_checkup_years: float = Field(..., ge=0, le=50)


class Recommendation(BaseModel):
    screening: str
    score: float
    rule_match: bool
    source: str


class RecommendRequest(BaseModel):
    patient: Patient
    top_k: int = Field(5, ge=1, le=10)
    alpha: float | None = Field(None, ge=0.0, le=1.0)
    beta:  float | None = Field(None, ge=0.0, le=1.0)
    gamma: float | None = Field(None, ge=0.0, le=1.0)


class RecommendResponse(BaseModel):
    patient_id: str
    weights: dict[str, float]
    recommendations: list[Recommendation]


class ExplainRequest(BaseModel):
    patient: Patient
    screening: str
    k: int = Field(3, ge=1, le=10)


class ExplainResponse(BaseModel):
    screening: str
    explanation: str
    sources: list[str]
    cached: bool = False


class HealthResponse(BaseModel):
    status: str
    cf_loaded: bool
    rag_loaded: bool
    n_patients: int
    n_screenings: int
    version: str
    model: dict[str, Any] | None = None


class ErrorEnvelope(BaseModel):
    error: dict[str, Any]


# ---------------------------------------------------------------------------
# Patient store (SQLite-backed; bootstraps from _DATA_PATH on first use)
# ---------------------------------------------------------------------------
def _load_patient(pid: str) -> dict[str, Any] | None:
    patientdb.init_db(bootstrap_csv=_DATA_PATH)
    return patientdb.get_patient(pid)


def _patient_count() -> int:
    patientdb.init_db(bootstrap_csv=_DATA_PATH)
    return patientdb.count_patients()


@lru_cache(maxsize=1)
def _get_cf() -> CollaborativeFilter | None:
    return CollaborativeFilter.load() if os.path.exists(_SVD_PATH) else None


@lru_cache(maxsize=1)
def _get_hybrid_default() -> HybridRecommender:
    cf = _get_cf()
    return HybridRecommender(
        alpha=0.6, beta=(0.1 if cf else 0.0), gamma=0.4, cf=cf,
    )


@lru_cache(maxsize=1)
def _get_rag():
    from engine.rag import GuidelineRAG
    return GuidelineRAG()


# ---------------------------------------------------------------------------
# API-key auth (opt-in via PCRE_API_KEY env var)
# ---------------------------------------------------------------------------
_API_KEY = os.environ.get("PCRE_API_KEY", "").strip()
_api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def require_api_key(key: str | None = Depends(_api_key_header)) -> None:
    """Enforced only when PCRE_API_KEY is set; otherwise a no-op."""
    if not _API_KEY:
        return
    if not key or key != _API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
    _PROM = CollectorRegistry()
    REQ_COUNT = Counter(
        "pcre_requests_total", "HTTP request count",
        ["method", "path", "status"], registry=_PROM,
    )
    REQ_LATENCY = Histogram(
        "pcre_request_latency_seconds", "HTTP request latency",
        ["path"], registry=_PROM,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    )
    CACHE_HITS = Counter(
        "pcre_explain_cache_hits_total", "Explanation cache hits",
        registry=_PROM,
    )
    CACHE_MISSES = Counter(
        "pcre_explain_cache_misses_total", "Explanation cache misses",
        registry=_PROM,
    )
    CACHE_SIZE = Gauge(
        "pcre_explain_cache_size", "Current explanation cache size",
        registry=_PROM,
    )
    _PROM_OK = True
except ImportError:
    _PROM_OK = False


# ---------------------------------------------------------------------------
# FastAPI app + middleware
# ---------------------------------------------------------------------------
VERSION = "0.3.0"

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("API starting", extra={"path": "startup"})
    yield
    log.info("API shutting down", extra={"path": "shutdown"})


app = FastAPI(
    title="PCRE — Preventive Care Recommender Engine",
    description="Hybrid rule + collaborative + content recommender with RAG explanations.",
    version=VERSION,
    lifespan=lifespan,
)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("PCRE_CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logger(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.time()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    except Exception:
        log.exception("unhandled", extra={
            "request_id": rid, "path": request.url.path, "method": request.method,
        })
        if _PROM_OK:
            REQ_COUNT.labels(request.method, request.url.path, "500").inc()
        raise
    dt = time.time() - t0
    log.info("req", extra={
        "request_id": rid, "path": request.url.path, "method": request.method,
        "status": status, "latency_ms": round(dt * 1000, 1),
    })
    if _PROM_OK and request.url.path != "/metrics":
        REQ_COUNT.labels(request.method, request.url.path, str(status)).inc()
        REQ_LATENCY.labels(request.url.path).observe(dt)
    response.headers["x-request-id"] = rid
    return response


@app.exception_handler(HTTPException)
async def http_error_envelope(request: Request, exc: HTTPException):
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {
            "code":       exc.status_code,
            "message":    exc.detail,
            "request_id": rid,
        }},
        headers={"x-request-id": rid} if rid else None,
    )


@app.exception_handler(RateLimitExceeded)
async def rate_limit_envelope(request: Request, exc: RateLimitExceeded):
    rid = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=429,
        content={"error": {
            "code":       429,
            "message":    f"Rate limit exceeded: {exc.detail}",
            "request_id": rid,
        }},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        n_patients = _patient_count()
    except Exception:
        n_patients = 0
    try:
        from engine.model_manifest import get_current
        model_info = get_current()
    except Exception:
        model_info = None
    return HealthResponse(
        status="ok",
        cf_loaded=_get_cf() is not None,
        rag_loaded=os.path.isdir(os.path.join(os.path.dirname(__file__), "..", "engine", "chroma_db")),
        n_patients=n_patients,
        n_screenings=len(SCREENING_NAMES),
        version=VERSION,
        model=model_info,
    )


@app.get("/screenings")
def screenings() -> dict[str, list[str]]:
    return {"screenings": SCREENING_NAMES}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    if not _PROM_OK:
        raise HTTPException(status_code=501, detail="prometheus_client not installed")
    try:
        from engine.explain_cache import stats as _cache_stats
        s = _cache_stats()
        CACHE_SIZE.set(s.get("size", 0))
    except Exception:
        pass
    return Response(generate_latest(_PROM), media_type=CONTENT_TYPE_LATEST)


class PatientListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    patients: list[dict[str, Any]]


class NewPatientRequest(BaseModel):
    name: str = Field(
        ..., min_length=1, max_length=200,
        description="Patient name — hashed on arrival, plaintext never persisted.",
    )
    age: int = Field(..., ge=0, le=120)
    sex: str = Field(..., pattern="^[MF]$")
    bmi: float = Field(..., ge=10, le=80)
    smoker: int = Field(..., ge=0, le=1)
    diabetes: int = Field(..., ge=0, le=1)
    hypertension: int = Field(..., ge=0, le=1)
    family_history_cancer: int = Field(..., ge=0, le=1)
    last_checkup_years: float = Field(..., ge=0, le=50)


@app.get("/patients", response_model=PatientListResponse)
def list_patients(limit: int = 50, offset: int = 0,
                  order: str = "created_desc") -> PatientListResponse:
    limit = max(1, min(limit, 500))
    offset = max(0, offset)
    return PatientListResponse(
        total=_patient_count(),
        limit=limit,
        offset=offset,
        patients=patientdb.list_patients(limit=limit, offset=offset, order=order),
    )


@app.get("/patients/{pid}", response_model=Patient)
def get_patient(pid: str) -> Patient:
    p = _load_patient(pid)
    if not p:
        raise HTTPException(status_code=404, detail=f"Patient {pid} not found")
    # The Patient model shows only the clinical fields we ever stored.
    return Patient(**{k: p[k] for k in (
        "patient_id", "age", "sex", "bmi", "smoker", "diabetes",
        "hypertension", "family_history_cancer", "last_checkup_years",
    )})


@app.post("/patients", response_model=Patient, status_code=201,
          dependencies=[Depends(require_api_key)])
def create_patient(req: NewPatientRequest) -> Patient:
    try:
        row = patientdb.add_patient(
            name=req.name,
            age=req.age, sex=req.sex, bmi=req.bmi,
            smoker=req.smoker, diabetes=req.diabetes,
            hypertension=req.hypertension,
            family_history_cancer=req.family_history_cancer,
            last_checkup_years=req.last_checkup_years,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    log.info("patient_created", extra={"path": "/patients",
                                       "status": 201})
    return Patient(**{k: row[k] for k in (
        "patient_id", "age", "sex", "bmi", "smoker", "diabetes",
        "hypertension", "family_history_cancer", "last_checkup_years",
    )})


@app.delete("/patients/{pid}", status_code=204,
            dependencies=[Depends(require_api_key)])
def delete_patient(pid: str) -> Response:
    if not patientdb.delete_patient(pid):
        raise HTTPException(status_code=404, detail=f"Patient {pid} not found")
    log.info("patient_deleted", extra={"path": "/patients", "status": 204})
    return Response(status_code=204)


@app.post("/recommend", response_model=RecommendResponse,
          dependencies=[Depends(require_api_key)])
@limiter.limit("60/minute")
def recommend(request: Request, req: RecommendRequest) -> RecommendResponse:
    patient = req.patient.model_dump()
    if req.alpha is not None or req.beta is not None or req.gamma is not None:
        default = _get_hybrid_default()
        a = req.alpha if req.alpha is not None else default.alpha
        b = req.beta  if req.beta  is not None else default.beta
        g = req.gamma if req.gamma is not None else default.gamma
        hybrid = HybridRecommender(alpha=a, beta=b, gamma=g, cf=_get_cf())
    else:
        hybrid = _get_hybrid_default()

    recs = hybrid.recommend(patient, top_k=req.top_k)
    return RecommendResponse(
        patient_id=patient["patient_id"],
        weights={"alpha": hybrid.alpha, "beta": hybrid.beta, "gamma": hybrid.gamma},
        recommendations=[Recommendation(**r) for r in recs],
    )


@app.post("/explain", response_model=ExplainResponse,
          dependencies=[Depends(require_api_key)])
@limiter.limit(os.environ.get("PCRE_EXPLAIN_RATE", "10/minute"))
def explain(request: Request, req: ExplainRequest) -> ExplainResponse:
    if req.screening not in SCREENING_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown screening '{req.screening}'. Use GET /screenings.",
        )

    # Persistent cache check
    from engine.explain_cache import get as cache_get, put as cache_put
    patient_dict = req.patient.model_dump()
    cached = cache_get(patient_dict, req.screening)
    if cached is not None:
        if _PROM_OK:
            CACHE_HITS.inc()
        return ExplainResponse(**cached, cached=True)
    if _PROM_OK:
        CACHE_MISSES.inc()

    try:
        rag = _get_rag()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"RAG unavailable: {e}") from e

    try:
        result = rag.explain(patient_dict, req.screening, k=req.k)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"LLM backend failed (is Ollama running?): {e}",
        ) from e

    cache_put(patient_dict, req.screening, result)
    return ExplainResponse(**result, cached=False)
