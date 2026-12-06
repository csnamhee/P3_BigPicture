"""Shared helpers for the Streamlit app: data loading, page styling and small UI pieces.

The R app keeps its pre-computed results in .rds files. export.R turned each one into
data/rds/<name>.json (an index) plus CSV files (data frames) and .f64 files (numeric arrays),
and load_rds() rebuilds the same nested structure here as dicts, DataFrames and NumPy arrays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data"
RDS = DATA / "rds"


# ---------------------------------------------------------------- data loading
def _build(node: dict):
    kind = node["type"]
    if kind == "csv":
        return pd.read_csv(RDS / node["file"], encoding="utf-8", keep_default_na=True)
    if kind == "array":
        dims = [int(d) for d in node["dim"]]
        arr = np.fromfile(RDS / node["file"], dtype="<f8")
        return arr.reshape(dims, order="F") if len(dims) > 1 else arr
    if kind == "list":
        return {k: _build(v) for k, v in node["items"].items()}
    value = node.get("value")
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


@st.cache_resource(show_spinner=False)
def load_rds(name: str):
    """Load one exported .rds file (cached once per server, shared by all sessions)."""
    with open(RDS / f"{name}.json", encoding="utf-8") as fh:
        return _build(json.load(fh))


def array_dimnames(name: str, *path: str):
    """Dimnames of an exported array, e.g. array_dimnames('pca_eval_cache', 'accuracy')."""
    with open(RDS / f"{name}.json", encoding="utf-8") as fh:
        node = json.load(fh)
    for p in path:
        node = node["items"][p]
    return node.get("dimnames")


# ---------------------------------------------------------------- styling
CSS = """
<style>
.block-container{max-width:1500px;padding-top:2.2rem}
html, body, [class*="css"]{font-family:-apple-system,'Segoe UI','Pretendard','Apple SD Gothic Neo','Malgun Gothic',sans-serif}
.hero{background:linear-gradient(135deg,#111827,#374151);color:#fff;border-radius:16px;padding:24px 30px;margin-bottom:18px}
.hero h1{margin:4px 0;font-size:28px;font-weight:700;color:#fff;padding:0}
.hero p{margin:0;color:#d1d5db}
.eb{font-size:12px;letter-spacing:.12em;font-weight:700;color:#6b7280;text-transform:uppercase}
.hero .eb{color:#9ca3af}
.step-title{margin:2px 0 6px;font-weight:700;font-size:24px}
.en{color:#6b7280;font-size:13px;font-style:italic;margin-bottom:8px}
.note{color:#6b7280;font-size:13px}
.quote{background:#fff;border:1px solid #e5e7eb;border-left:5px solid #1f2937;border-radius:14px;padding:16px 22px;margin-bottom:10px;font-size:16px;font-weight:600}
.guide{background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;padding:10px 14px;margin-bottom:12px;font-size:13px;color:#1e3a8a}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:14px 18px;margin-bottom:12px;height:100%}
.card b{display:block;margin-bottom:4px}
.fact{display:inline-block;background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:5px 12px;margin:0 8px 8px 0;font-size:13px}
.ins{margin-top:10px;background:#f9fafb;border:1px solid #e5e7eb;border-radius:12px;padding:12px}
.ins-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.cell{background:#fff;border:1px solid #e5e7eb;border-top:3px solid #1f2937;border-radius:10px;padding:10px 14px;font-size:14px}
.cell > b{display:block;font-size:12px;color:#374151;margin-bottom:2px}
.cell ul{padding-left:18px;margin:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:12px}
.kpi{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:12px 16px}
.kpi .v{font-size:26px;font-weight:700}
.kpi .l{font-size:12px;color:#6b7280}
table.t{border-collapse:collapse;width:100%;font-size:14px;background:#fff}
table.t th{background:#f3f4f6;text-align:left;padding:8px 10px;border:1px solid #e5e7eb;white-space:nowrap}
table.t td{padding:8px 10px;border:1px solid #e5e7eb;vertical-align:top}
table.t td.n, table.t th.n{text-align:right}
table.t tr.hl td{background:#eff6ff;font-weight:600}
table.t td.best{background:#dcfce7;font-weight:600}
.dep{background:#dcfce7;color:#166534;font-weight:700;border-radius:6px;padding:1px 8px;font-size:12px}
.res{background:#e5e7eb;color:#374151;font-weight:700;border-radius:6px;padding:1px 8px;font-size:12px}
div[data-testid="stTabs"] button p{font-size:16px;font-weight:600}
@media(max-width:900px){.ins-grid,.kpis{grid-template-columns:1fr}}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def hero(eyebrow: str, title: str, sub: str):
    html(f'<div class="hero"><div class="eb">{eyebrow}</div><h1>{title}</h1><p>{sub}</p></div>')


def step_header(n, tag: str, title: str, lead: str | None = None, anchor: str | None = None):
    a = f'<a name="{anchor}"></a>' if anchor else ""
    html(f'{a}<div class="eb">STEP {n} · {tag}</div><div class="step-title">{title}</div>'
         + (f'<div class="en">{lead}</div>' if lead else ""))


def ul(items) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def insight(look, see, learned, nxt, title="INSIGHT"):
    """Four-cell insight card, same layout as the Shiny app (strings may contain HTML)."""
    def body(x):
        return ul(x) if isinstance(x, (list, tuple)) else x
    html(f'''<div class="ins"><div class="eb" style="margin-bottom:8px">{title}</div><div class="ins-grid">
      <div class="cell"><b>① Look at</b>{body(look)}</div>
      <div class="cell"><b>② What we see</b>{body(see)}</div>
      <div class="cell"><b>③ What we learned</b>{body(learned)}</div>
      <div class="cell"><b>④ Next question</b>{body(nxt)}</div></div></div>''')


def table_html(df: pd.DataFrame, num_cols=(), highlight_rows=(), best_cells=None, cls="t") -> str:
    """Small HTML table. best_cells: set of (row_index, column) to shade green."""
    best_cells = best_cells or set()
    head = "".join(f'<th class="{"n" if c in num_cols else ""}">{c}</th>' for c in df.columns)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        tds = "".join(
            f'<td class="{" ".join(x for x in ["n" if c in num_cols else "", "best" if (i, c) in best_cells else ""] if x)}">{r[c]}</td>'
            for c in df.columns)
        rows.append(f'<tr class="{"hl" if i in highlight_rows else ""}">{tds}</tr>')
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


PLOTLY_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def plot(fig, height=None, key=None):
    if height:
        fig.update_layout(height=height)
    fig.update_layout(template="plotly_white", font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=13),
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CFG, key=key)
