"""
Dash dashboard for the Preventive Care Recommender Engine.

Run:
  python -m dashboard.app
Then open http://127.0.0.1:8050

Configure the patient CSV via PCRE_PATIENTS_CSV (defaults to data/patients.csv).
Styles are in dashboard/assets/style.css and auto-loaded by Dash.
"""

from __future__ import annotations

import io
import csv as _csv
import os
import sys
from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update
from dash.dependencies import ALL, MATCH
from dash.exceptions import PreventUpdate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data import db as patientdb  # noqa: E402
from engine.model_manifest import get_current as _get_current_manifest  # noqa: E402
from engine.recommender import (  # noqa: E402
    CollaborativeFilter,
    HybridRecommender,
    RuleEngine,
)

# ---------------------------------------------------------------------------
# Configuration / constants
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CSV = os.path.join(_HERE, "..", "data", "patients.csv")
_DATA_PATH = os.environ.get("PCRE_PATIENTS_CSV", _DEFAULT_CSV)
_SVD_PATH  = os.environ.get(
    "PCRE_SVD_MODEL",
    os.path.join(_HERE, "..", "engine", "svd_model.pkl"),
)

# USPSTF letter grades by screening — surfaced as a small badge on each rec.
USPSTF_GRADES: dict[str, str] = {
    "mammography":              "B",
    "colorectal_cancer":        "A",
    "lung_cancer":              "B",
    "diabetes_screening":       "B",
    "hypertension":             "A",
    "depression_screening":     "B",
    "osteoporosis":             "B",
    "cervical_cancer":          "A",
    "cholesterol":              "A",
    "obesity_counseling":       "B",
    "abdominal_aortic_aneurysm": "B",
    "tobacco_cessation":        "A",
}

MAX_DROPDOWN_OPTIONS = 200  # cap list size so picker stays snappy on 5k+ patients

# ---------------------------------------------------------------------------
# Load patients + models  (SQLite-backed; CSV is only the bootstrap source)
# ---------------------------------------------------------------------------
patientdb.init_db(bootstrap_csv=_DATA_PATH)


def _load_patients() -> dict[str, dict[str, Any]]:
    """Read every patient from the DB. SQLite makes this sub-10ms for 5k rows."""
    rows = patientdb.list_patients(limit=100_000, offset=0, order="id_asc")
    return {r["patient_id"]: r for r in rows}


def _patient_ids_sorted() -> list[str]:
    return patientdb.all_ids()

_CF = None
if os.path.exists(_SVD_PATH):
    try:
        _CF = CollaborativeFilter.load()
    except Exception:
        _CF = None

HYBRID = HybridRecommender(alpha=0.6, beta=(0.1 if _CF else 0.0), gamma=0.4, cf=_CF)
RULE_ENGINE = RuleEngine()

# RAG is lazy — first /explain click triggers embedding load and Ollama call
_RAG = None
def _get_rag():
    global _RAG
    if _RAG is None:
        from engine.rag import GuidelineRAG
        _RAG = GuidelineRAG()
    return _RAG


def _dataset_label() -> str:
    base = os.path.basename(_DATA_PATH)
    if "nhanes" in base.lower():
        return "NHANES 2017–2018"
    if base == "patients.csv":
        return "Synthetic (Faker)"
    return base


def _model_meta() -> dict[str, Any]:
    m = _get_current_manifest() or {}
    return {
        "rmse": m.get("metrics", {}).get("cv_rmse"),
        "rows": m.get("training_rows"),
        "training_data": m.get("training_data", "—"),
        "created": (m.get("created_at") or "—")[:10],
    }


MODEL_META = _model_meta()


# ---------------------------------------------------------------------------
# Reusable view helpers
# ---------------------------------------------------------------------------
def _patient_display_label(p: dict[str, Any]) -> str:
    sex = "F" if p["sex"] == "F" else "M"
    flags = []
    if p["smoker"]: flags.append("smk")
    if p["diabetes"]: flags.append("dm")
    if p["hypertension"]: flags.append("htn")
    flag_str = f" · {'/'.join(flags)}" if flags else ""
    return f"{p['patient_id']}  ·  {p['age']}{sex}  ·  BMI {p['bmi']:.1f}{flag_str}"


def _make_options(ids: list[str], cache: dict[str, dict] | None = None) -> list[dict]:
    cache = cache if cache is not None else _load_patients()
    return [
        {"label": _patient_display_label(cache[pid]), "value": pid}
        for pid in ids if pid in cache
    ]


def stat_card(label: str, value: str, tone: str = "") -> html.Div:
    return html.Div(
        [html.Div(label, className="label"), html.Div(value, className=f"value {tone}")],
        className="pcre-stat",
    )


def patient_profile(p: dict[str, Any]) -> html.Div:
    def row(label: str, value, flag_pos: bool = False) -> html.Div:
        cls = "v pcre-flag-pos" if flag_pos else "v"
        return html.Div(
            [html.Span(label, className="k"), html.Span(value, className=cls)],
            className="pcre-row",
        )

    def yn(v: int) -> str: return "Yes" if v else "No"

    return html.Div([
        html.Div(p["patient_id"], className="pcre-profile-id"),
        html.Div(
            f"{p['age']}-year-old {'female' if p['sex'] == 'F' else 'male'}",
            className="pcre-profile-sub",
        ),
        row("Age", p["age"]),
        row("Sex", "Female" if p["sex"] == "F" else "Male"),
        row("BMI", f"{p['bmi']:.1f}", flag_pos=p["bmi"] >= 30),
        row("Smoker", yn(p["smoker"]), flag_pos=bool(p["smoker"])),
        row("Diabetes", yn(p["diabetes"]), flag_pos=bool(p["diabetes"])),
        row("Hypertension", yn(p["hypertension"]), flag_pos=bool(p["hypertension"])),
        row("Family hx cancer", yn(p["family_history_cancer"]),
            flag_pos=bool(p["family_history_cancer"])),
        row("Years since last checkup", f"{p['last_checkup_years']:.1f}",
            flag_pos=p["last_checkup_years"] >= 3),
    ])


def score_chart(recs: list[dict]) -> dcc.Graph:
    names = [r["screening"].replace("_", " ").title() for r in recs][::-1]
    scores = [r["score"] for r in recs][::-1]
    colors = ["#10b981" if r["rule_match"] else "#2563eb" for r in recs][::-1]
    fig = go.Figure(go.Bar(
        x=scores, y=names, orientation="h", marker_color=colors,
        text=[f"{s:.2f}" for s in scores], textposition="outside",
        hovertemplate="<b>%{y}</b><br>score = %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=max(230, 36 * len(recs) + 80),
        margin=dict(l=10, r=40, t=10, b=30),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        xaxis=dict(
            range=[0, (max(scores) * 1.25) if scores else 1],
            title="Hybrid score", gridcolor="#f3f4f6", zeroline=False,
        ),
        yaxis=dict(automargin=True, tickfont=dict(size=12)),
        showlegend=False,
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI", size=12),
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def recommendation_card(r: dict, idx: int) -> html.Div:
    match = r["rule_match"]
    badge_cls = "match" if match else "model"
    badge_text = "Rule match" if match else "Model only"
    grade = USPSTF_GRADES.get(r["screening"])
    badge_nodes = [html.Span(badge_text, className=f"pcre-badge {badge_cls}")]
    if grade:
        badge_nodes.append(html.Span(f"Grade {grade}", className="pcre-badge grade"))

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(
                                f"{idx + 1}. {r['screening'].replace('_', ' ').title()}",
                                className="pcre-rec-title",
                            ),
                            html.Span(" "),
                            *badge_nodes,
                        ]
                    ),
                    html.Span(f"{r['score']:.3f}", className="pcre-rec-score"),
                ],
                className="pcre-rec-head",
            ),
            html.Div(
                [
                    html.Button(
                        "Explain with RAG",
                        id={"type": "explain-btn", "screening": r["screening"]},
                        n_clicks=0,
                        className="pcre-btn",
                    ),
                ],
                className="pcre-btn-row",
            ),
            dcc.Loading(
                html.Div(id={"type": "explain-out", "screening": r["screening"]}),
                type="dot", color="#2563eb",
            ),
        ],
        className="pcre-rec rule-match" if match else "pcre-rec",
    )


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
app = Dash(__name__, title="PCRE — Preventive Care Recommender", update_title=None)
server = app.server  # expose WSGI app for gunicorn

_INITIAL_PATIENTS = _load_patients()
_INITIAL_IDS = _patient_ids_sorted()
_default_patient = "P00042" if "P00042" in _INITIAL_PATIENTS else (
    _INITIAL_IDS[0] if _INITIAL_IDS else None
)

app.layout = html.Div(
    [
        # ---- Top bar ----
        html.Div(
            [
                html.Div(
                    [
                        html.H1("Preventive Care Recommender"),
                        html.Div(
                            "Hybrid rule + collaborative + content model, grounded by USPSTF RAG",
                            className="subtitle",
                        ),
                    ],
                    className="pcre-brand",
                ),
                html.Div(
                    [
                        stat_card("Dataset", _dataset_label()),
                        html.Div(
                            [html.Div("Patients", className="label"),
                             html.Div(
                                 f"{len(_INITIAL_PATIENTS):,}",
                                 id="stat-patient-count", className="value",
                             )],
                            className="pcre-stat",
                        ),
                        stat_card("Screenings", str(len(USPSTF_GRADES))),
                        stat_card(
                            "Model RMSE",
                            f"{MODEL_META['rmse']:.3f}" if MODEL_META["rmse"] else "—",
                        ),
                        stat_card(
                            "CF model",
                            "loaded" if _CF is not None else "off",
                            tone="ok" if _CF is not None else "warn",
                        ),
                    ],
                    className="pcre-stats",
                ),
            ],
            className="pcre-topbar",
        ),

        # ---- Main grid ----
        html.Div(
            [
                # Left column
                html.Div(
                    [
                        html.Div(
                            [
                                html.H3("Patient"),
                                html.Div(
                                    [
                                        html.Label("Search / select patient"),
                                        dcc.Dropdown(
                                            id="patient-dropdown",
                                            options=_make_options(
                                                _INITIAL_IDS[:MAX_DROPDOWN_OPTIONS],
                                                _INITIAL_PATIENTS,
                                            ),
                                            value=_default_patient,
                                            clearable=False,
                                            placeholder="Type an ID, e.g. P00042",
                                        ),
                                        html.Label("Top-k recommendations"),
                                        dcc.Slider(
                                            id="topk-slider",
                                            min=1, max=10, step=1, value=5,
                                            marks={i: str(i) for i in range(1, 11)},
                                            tooltip={"placement": "bottom",
                                                     "always_visible": False},
                                        ),
                                        html.Label("Scoring weights"),
                                        html.Div(
                                            "α rule  ·  β CF  ·  γ content",
                                            style={"fontSize": "11px",
                                                   "color": "var(--subtle)",
                                                   "marginBottom": "4px"},
                                        ),
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Span("α", style={"fontSize": "11px",
                                                                              "color": "var(--muted)"}),
                                                        dcc.Input(id="alpha", type="number",
                                                                  min=0, max=1, step=0.05,
                                                                  value=0.6,
                                                                  style={"width": "100%"}),
                                                    ],
                                                    style={"flex": "1"},
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span("β", style={"fontSize": "11px",
                                                                              "color": "var(--muted)"}),
                                                        dcc.Input(id="beta", type="number",
                                                                  min=0, max=1, step=0.05,
                                                                  value=0.1 if _CF else 0.0,
                                                                  style={"width": "100%"}),
                                                    ],
                                                    style={"flex": "1"},
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span("γ", style={"fontSize": "11px",
                                                                              "color": "var(--muted)"}),
                                                        dcc.Input(id="gamma", type="number",
                                                                  min=0, max=1, step=0.05,
                                                                  value=0.4,
                                                                  style={"width": "100%"}),
                                                    ],
                                                    style={"flex": "1"},
                                                ),
                                            ],
                                            style={"display": "flex", "gap": "8px"},
                                        ),
                                    ],
                                    className="pcre-picker",
                                ),
                            ],
                            className="pcre-card",
                        ),
                        html.Div(
                            [html.H3("Patient profile"), html.Div(id="profile-card")],
                            className="pcre-card",
                        ),
                    ],
                ),

                # Right column
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.H3("Recommendations",
                                                style={"display": "inline-block",
                                                       "marginRight": "12px"}),
                                        html.Span(id="rec-meta",
                                                  style={"color": "var(--muted)",
                                                         "fontSize": "12px"}),
                                        html.Div(
                                            [
                                                html.Button(
                                                    "Download CSV",
                                                    id="download-btn", n_clicks=0,
                                                    className="pcre-btn pcre-btn-ghost",
                                                ),
                                                dcc.Download(id="download-recs"),
                                            ],
                                            style={"float": "right"},
                                        ),
                                    ],
                                    style={"display": "flex",
                                           "justifyContent": "space-between",
                                           "alignItems": "center",
                                           "marginBottom": "10px",
                                           "flexWrap": "wrap"},
                                ),
                                dcc.Loading(
                                    html.Div(id="chart-container"),
                                    type="dot", color="#2563eb",
                                ),
                            ],
                            className="pcre-card",
                        ),
                        dcc.Loading(
                            html.Div(id="recs-container"),
                            type="dot", color="#2563eb",
                        ),
                    ],
                ),
            ],
            className="pcre-page",
        ),

        # ---- Roster management (add / list / delete) ----
        html.Div(
            [
                html.Details(
                    [
                        html.Summary("Add new patient",
                                     className="pcre-details-summary"),
                        html.Div(
                            [
                                html.Div(
                                    "Patient name is hashed on submit — "
                                    "plaintext is never stored. Only clinical "
                                    "fields below are persisted.",
                                    className="pcre-hint",
                                ),
                                html.Div([
                                    html.Div([html.Label("Name *"),
                                              dcc.Input(id="nu-name", type="text",
                                                        placeholder="Jane Doe",
                                                        maxLength=200,
                                                        className="pcre-input")],
                                             className="pcre-form-field wide"),
                                    html.Div([html.Label("Age *"),
                                              dcc.Input(id="nu-age", type="number",
                                                        min=0, max=120,
                                                        className="pcre-input")],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Sex *"),
                                              dcc.Dropdown(
                                                  id="nu-sex",
                                                  options=[{"label": "Female", "value": "F"},
                                                           {"label": "Male",   "value": "M"}],
                                                  clearable=False)],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("BMI *"),
                                              dcc.Input(id="nu-bmi", type="number",
                                                        min=10, max=80, step=0.1,
                                                        className="pcre-input")],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Smoker"),
                                              dcc.Dropdown(
                                                  id="nu-smoker",
                                                  options=[{"label": "No", "value": 0},
                                                           {"label": "Yes", "value": 1}],
                                                  value=0, clearable=False)],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Diabetes"),
                                              dcc.Dropdown(
                                                  id="nu-diabetes",
                                                  options=[{"label": "No", "value": 0},
                                                           {"label": "Yes", "value": 1}],
                                                  value=0, clearable=False)],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Hypertension"),
                                              dcc.Dropdown(
                                                  id="nu-htn",
                                                  options=[{"label": "No", "value": 0},
                                                           {"label": "Yes", "value": 1}],
                                                  value=0, clearable=False)],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Family hx cancer"),
                                              dcc.Dropdown(
                                                  id="nu-fhx",
                                                  options=[{"label": "No", "value": 0},
                                                           {"label": "Yes", "value": 1}],
                                                  value=0, clearable=False)],
                                             className="pcre-form-field"),
                                    html.Div([html.Label("Years since checkup"),
                                              dcc.Input(id="nu-checkup", type="number",
                                                        min=0, max=50, step=0.1, value=1.0,
                                                        className="pcre-input")],
                                             className="pcre-form-field"),
                                ], className="pcre-form-grid"),
                                html.Div([
                                    html.Button("Save patient", id="nu-submit",
                                                n_clicks=0, className="pcre-btn"),
                                    html.Span(id="nu-feedback",
                                              className="pcre-form-feedback"),
                                ], className="pcre-form-actions"),
                            ],
                            className="pcre-details-body",
                        ),
                    ],
                    className="pcre-card pcre-details",
                ),

                html.Details(
                    [
                        html.Summary("Patient roster",
                                     className="pcre-details-summary"),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Span(id="roster-meta",
                                                  className="pcre-roster-meta"),
                                        html.Div(
                                            [
                                                html.Button("« Prev",
                                                            id="roster-prev",
                                                            n_clicks=0,
                                                            className="pcre-btn pcre-btn-ghost"),
                                                html.Button("Next »",
                                                            id="roster-next",
                                                            n_clicks=0,
                                                            className="pcre-btn pcre-btn-ghost"),
                                            ],
                                            className="pcre-btn-row",
                                            style={"marginTop": "0",
                                                   "marginLeft": "auto"},
                                        ),
                                    ],
                                    style={"display": "flex",
                                           "justifyContent": "space-between",
                                           "alignItems": "center",
                                           "marginBottom": "10px",
                                           "flexWrap": "wrap"},
                                ),
                                html.Div(id="roster-table"),
                                dcc.Store(id="roster-offset", data=0),
                            ],
                            className="pcre-details-body",
                        ),
                    ],
                    open=True,
                    className="pcre-card pcre-details",
                ),
            ],
            className="pcre-crud",
        ),

        # ---- Footer ----
        html.Div(
            [
                html.Span("PCRE · "),
                html.Span(f"model: {MODEL_META['training_data']} "
                          f"({MODEL_META['created']})"),
                html.Span("  ·  API: "),
                html.Code("http://localhost:8000"),
                html.Span("  ·  Dashboard: "),
                html.Code("http://localhost:8050"),
            ],
            className="pcre-footer",
        ),

        # Hidden store for current recs (fuels CSV download)
        dcc.Store(id="recs-store"),
    ]
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@app.callback(
    Output("patient-dropdown", "options"),
    Input("patient-dropdown", "search_value"),
    State("patient-dropdown", "value"),
)
def filter_patient_options(search: str | None, current: str | None):
    """Server-side search over 5k+ IDs so the picker stays responsive."""
    all_ids = _patient_ids_sorted()
    if not search:
        base = all_ids[:MAX_DROPDOWN_OPTIONS]
    else:
        q = search.strip().upper()
        base = [pid for pid in all_ids if q in pid.upper()][:MAX_DROPDOWN_OPTIONS]
    if current and current not in base:
        base = [current, *base][:MAX_DROPDOWN_OPTIONS]
    return _make_options(base)


@app.callback(
    Output("profile-card", "children"),
    Output("chart-container", "children"),
    Output("recs-container", "children"),
    Output("rec-meta", "children"),
    Output("recs-store", "data"),
    Input("patient-dropdown", "value"),
    Input("topk-slider", "value"),
    Input("alpha", "value"),
    Input("beta", "value"),
    Input("gamma", "value"),
)
def refresh(patient_id: str, top_k: int, alpha, beta, gamma):
    if not patient_id:
        raise PreventUpdate
    p = patientdb.get_patient(patient_id)
    if not p:
        raise PreventUpdate

    # Safe weight coercion so empty inputs don't crash the callback.
    def _w(v, default):
        try: return float(v) if v is not None else default
        except (TypeError, ValueError): return default
    a, b, g = _w(alpha, 0.6), _w(beta, 0.1 if _CF else 0.0), _w(gamma, 0.4)

    rec_engine = HybridRecommender(alpha=a, beta=b, gamma=g, cf=_CF)
    recs = rec_engine.recommend(p, top_k=top_k)

    profile = patient_profile(p)
    chart = score_chart(recs)
    cards = [recommendation_card(r, i) for i, r in enumerate(recs)]
    n_matches = sum(1 for r in recs if r["rule_match"])
    meta = (f"{len(recs)} shown  ·  {n_matches} rule match"
            f"{'es' if n_matches != 1 else ''}  ·  α={a:.2f} β={b:.2f} γ={g:.2f}")
    return profile, chart, cards, meta, {"patient_id": patient_id, "recs": recs}


@app.callback(
    Output("download-recs", "data"),
    Input("download-btn", "n_clicks"),
    State("recs-store", "data"),
    prevent_initial_call=True,
)
def download_csv(n_clicks, data):
    if not data or not data.get("recs"):
        return no_update
    buf = io.StringIO()
    writer = _csv.writer(buf)
    writer.writerow(["patient_id", "rank", "screening", "score",
                     "rule_match", "uspstf_grade", "source"])
    for i, r in enumerate(data["recs"], 1):
        writer.writerow([
            data["patient_id"], i, r["screening"],
            f"{r['score']:.4f}", r["rule_match"],
            USPSTF_GRADES.get(r["screening"], ""),
            r.get("source", ""),
        ])
    return dict(content=buf.getvalue(),
                filename=f"pcre_{data['patient_id']}_recs.csv")


@app.callback(
    Output({"type": "explain-out", "screening": MATCH}, "children"),
    Input({"type": "explain-btn", "screening": MATCH}, "n_clicks"),
    State({"type": "explain-btn", "screening": MATCH}, "id"),
    State("patient-dropdown", "value"),
    prevent_initial_call=True,
)
def explain(n_clicks, btn_id, patient_id):
    if not n_clicks:
        return no_update
    screening = btn_id["screening"]
    patient = patientdb.get_patient(patient_id)
    if not patient:
        return no_update
    try:
        rag = _get_rag()
        result = rag.explain(patient, screening)
    except Exception as e:
        return html.Div(
            [
                html.Strong("RAG unavailable. "),
                html.Span(f"{e}"),
                html.Br(),
                html.Span(
                    "Start Ollama with `ollama serve` and pull the model "
                    "(`ollama pull llama3.2`), then click Explain again.",
                    style={"fontSize": "12px", "color": "var(--muted)"},
                ),
            ],
            className="pcre-rag-error",
        )

    cached = result.get("cached", False)
    children = [
        dcc.Markdown(
            result["explanation"],
            className="pcre-rag-markdown",
            link_target="_blank",
        ),
        html.Div(
            [
                html.Span("Sources:", className="label"),
                html.Code(", ".join(result["sources"])),
                *(
                    [html.Span("CACHED", className="pcre-rag-cached-tag")]
                    if cached else []
                ),
            ],
            className="pcre-rag-meta",
        ),
    ]
    return html.Div(children, className="pcre-rag cached" if cached else "pcre-rag")


ROSTER_PAGE_SIZE = 20


def _roster_table(offset: int) -> html.Div:
    total = patientdb.count_patients()
    offset = max(0, min(offset, max(0, total - 1)))
    rows = patientdb.list_patients(
        limit=ROSTER_PAGE_SIZE, offset=offset, order="created_desc",
    )
    if not rows:
        return html.Div("No patients yet.", className="pcre-hint")
    header = html.Thead(html.Tr([
        html.Th("ID"), html.Th("Age"), html.Th("Sex"), html.Th("BMI"),
        html.Th("Smk"), html.Th("DM"), html.Th("HTN"), html.Th("FHx"),
        html.Th("Checkup"), html.Th("Added"), html.Th(""),
    ]))
    def yn(v): return "•" if v else ""
    body = html.Tbody([
        html.Tr([
            html.Td(r["patient_id"], className="mono"),
            html.Td(r["age"]),
            html.Td(r["sex"]),
            html.Td(f"{r['bmi']:.1f}"),
            html.Td(yn(r["smoker"])),
            html.Td(yn(r["diabetes"])),
            html.Td(yn(r["hypertension"])),
            html.Td(yn(r["family_history_cancer"])),
            html.Td(f"{r['last_checkup_years']:.1f}y"),
            html.Td((r.get("created_at") or "")[:10], className="muted"),
            html.Td(html.Button(
                "Delete",
                id={"type": "roster-del", "pid": r["patient_id"]},
                n_clicks=0,
                className="pcre-btn pcre-btn-danger",
            )),
        ]) for r in rows
    ])
    return html.Div(html.Table([header, body], className="pcre-roster-table"))


@app.callback(
    Output("roster-table", "children"),
    Output("roster-offset", "data"),
    Output("roster-meta", "children"),
    Output("stat-patient-count", "children"),
    Input("roster-offset", "data"),
    Input("roster-prev", "n_clicks"),
    Input("roster-next", "n_clicks"),
    Input("nu-feedback", "children"),        # re-render after add
    Input({"type": "roster-del", "pid": ALL}, "n_clicks"),
    prevent_initial_call=False,
)
def render_roster(offset, prev_clicks, next_clicks, _feedback, del_clicks):
    trig = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""

    # Handle delete click on a row button
    if trig.startswith("{") and '"roster-del"' in trig:
        import json as _json
        try:
            btn_id = _json.loads(trig.split(".n_clicks")[0])
            patientdb.delete_patient(btn_id["pid"])
        except (ValueError, KeyError):
            pass

    if trig == "roster-prev.n_clicks":
        offset = max(0, (offset or 0) - ROSTER_PAGE_SIZE)
    elif trig == "roster-next.n_clicks":
        offset = (offset or 0) + ROSTER_PAGE_SIZE

    total = patientdb.count_patients()
    offset = max(0, min(offset or 0, max(0, total - 1)))
    shown_from = offset + 1 if total else 0
    shown_to   = min(offset + ROSTER_PAGE_SIZE, total)
    meta = f"showing {shown_from}–{shown_to} of {total:,} patients"
    return _roster_table(offset), offset, meta, f"{total:,}"


@app.callback(
    Output("nu-feedback", "children"),
    Output("nu-name", "value"),
    Output("nu-age", "value"),
    Output("nu-bmi", "value"),
    Input("nu-submit", "n_clicks"),
    State("nu-name", "value"),
    State("nu-age", "value"),
    State("nu-sex", "value"),
    State("nu-bmi", "value"),
    State("nu-smoker", "value"),
    State("nu-diabetes", "value"),
    State("nu-htn", "value"),
    State("nu-fhx", "value"),
    State("nu-checkup", "value"),
    prevent_initial_call=True,
)
def add_new_patient(n, name, age, sex, bmi, smoker, diabetes, htn, fhx, checkup):
    if not n:
        raise PreventUpdate
    try:
        if not name or not name.strip():
            return html.Span("✗ name is required", className="err"), name, age, bmi
        if age is None or sex is None or bmi is None:
            return (html.Span("✗ age, sex, and BMI are required",
                              className="err"), name, age, bmi)
        row = patientdb.add_patient(
            name=name.strip(),
            age=int(age), sex=sex, bmi=float(bmi),
            smoker=int(smoker or 0), diabetes=int(diabetes or 0),
            hypertension=int(htn or 0),
            family_history_cancer=int(fhx or 0),
            last_checkup_years=float(checkup if checkup is not None else 1.0),
        )
    except Exception as e:
        return html.Span(f"✗ {e}", className="err"), name, age, bmi
    return (
        html.Span(f"✓ saved as {row['patient_id']} — name hashed, not stored",
                  className="ok"),
        "", None, None,
    )


if __name__ == "__main__":
    app.run(debug=False, port=8050, host="0.0.0.0")
