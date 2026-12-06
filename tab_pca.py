"""PCA tab: shoe image search and evaluation, ported from R/tab_pca.R.

The app never refits PCA: it loads the fitted model (pca_model) and the pre-computed train/validation
results (pca_eval_cache). Live work is only projecting one image and computing distances.
"""
from __future__ import annotations

import io

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from plotly.subplots import make_subplots

from common import DATA, html, plot, table_html, load_rds

CAT_COLS = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
METRIC_COLS = {"cosine": "#2563eb", "euclidean": "#f59e0b", "manhattan": "#10b981", "std_euclidean": "#a855f7"}
INFERNO = matplotlib.colormaps["inferno"]


@st.cache_resource(show_spinner=False)
def model():
    m, e = load_rds("pca_model"), load_rds("pca_eval_cache")
    pca = m["pca"]
    lam = pca["sdev"] ** 2
    n_pc = int(m["n_pc"])
    sc = None
    f = DATA / "selfcheck" / "labels.csv"
    if f.exists():
        sc = pd.read_csv(f)
    return dict(rot=pca["rotation"], center=pca["center"], xt=pca["x"].T.copy(), lam=lam,
                evr=np.cumsum(lam[:n_pc]) / m["total_variance"], total=m["total_variance"],
                meta=m["meta"], cats=list(e["categories"]), metrics=dict(e["metrics"]), e=e, sc=sc,
                mkeys=list(e["metrics"].keys()))


def read_vec(src) -> np.ndarray:
    """Image -> 4,096 vector (grayscale 64x64, 0-255, row-major), same preprocessing as Project 2."""
    im = Image.open(src).convert("L").resize((64, 64), Image.LANCZOS)
    return np.asarray(im, dtype=float).ravel()


@st.cache_resource
def _shoes():
    return np.load(DATA / "shoes.npy")   # 2000 x 64 x 64 catalogue, uint8 (one file instead of 2000 PNGs)


def shoe(i):
    return _shoes()[int(i) - 1].astype(float).ravel()


def project(M, v):
    return (v - M["center"]) @ M["rot"]


def rebuild(M, s, K):
    return M["center"] + M["rot"][:, :K] @ s[:K]


def dist(M, s, K, metric):
    C = M["xt"][:K]
    q = s[:K]
    D = C - q[:, None]
    if metric == "cosine":
        return 1 - (C * q[:, None]).sum(0) / np.maximum(np.sqrt((C ** 2).sum(0) * (q ** 2).sum()), np.finfo(float).eps)
    if metric == "euclidean":
        return np.sqrt((D ** 2).sum(0))
    if metric == "manhattan":
        return np.abs(D).sum(0)
    return np.sqrt((D ** 2 / M["lam"][:K, None]).sum(0))


def vote(cats):
    vc = pd.Series(cats).value_counts()
    top = set(vc[vc == vc.max()].index)
    return next(c for c in cats if c in top)


def search(M, v, K, metric, exclude=None, n=5):
    s = project(M, v)
    d = dist(M, s, K, metric)
    ids = M["meta"]["id"].to_numpy()
    if exclude is not None:
        d = d.copy()
        d[ids == exclude] = np.inf
    o = np.argsort(d, kind="stable")[:n]
    top = pd.DataFrame({"id": ids[o], "category": M["meta"]["category"].to_numpy()[o], "distance": d[o]})
    return dict(scores=s, rebuilt=rebuild(M, s, K), top=top, pred=vote(top.category.tolist()))


clip = lambda v: np.clip(v, 0, 255)


def shift(v, dx=0, dy=0):
    if dx == 0 and dy == 0:
        return v
    m = v.reshape(64, 64)
    out = np.full((64, 64), np.median(np.concatenate([m[0], m[63], m[:, 0], m[:, 63]])))
    r0, r1 = max(0, -dy), min(64, 64 - dy)
    c0, c1 = max(0, -dx), min(64, 64 - dx)
    out[r0 + dy:r1 + dy, c0 + dx:c1 + dx] = m[r0:r1, c0:c1]
    return out.ravel()


def to_img(v, err=False, size=170):
    m = v.reshape(64, 64)
    if err:
        rgb = (INFERNO(np.clip(m, 0, 128) / 128)[:, :, :3] * 255).astype(np.uint8)
        im = Image.fromarray(rgb)
    else:
        im = Image.fromarray(clip(m).astype(np.uint8), mode="L")
    return im.resize((size, size), Image.NEAREST)


def image_row(vecs, titles, err=None):
    err = err or [False] * len(vecs)
    cols = st.columns(len(vecs))
    for c, v, t, e in zip(cols, vecs, titles, err):
        c.image(to_img(v, e, 200), caption=t, width=200)


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def card(concept, lines):
    html(f'''<div class="ins"><div class="eb" style="margin-bottom:8px">CONCEPT &amp; INSIGHT</div><div class="ins-grid">
      <div class="cell"><b>① Concept</b><p style="margin:0">{concept}</p></div>
      <div class="cell"><b>② Insight</b><ul>{"".join(f"<li>{x}</li>" for x in lines)}</ul></div></div></div>''')


def header(n, tag, title, lede, anchor):
    html(f'<a name="{anchor}"></a><div class="eb">STEP {n} · {tag}</div><div class="step-title">{title}</div><div class="en" style="font-style:normal">{lede}</div>')


def render():
    M = model()
    e, cats, metrics, meta = M["e"], M["cats"], M["metrics"], M["meta"]
    Kmax, Kdef = int(e["K_max"]), int(e["K_default"])
    mk = M["mkeys"]
    html(f'''<div class="hero"><div class="eb">DIMENSIONALITY REDUCTION</div><h1>PCA Shoe Search &amp; Evaluation</h1>
      <p>Compress 4,096-dimensional shoe images into K principal components, retrieve nearest matches, and evaluate distance metrics, errors, and robustness.</p>
      <div class="kpis" style="margin-top:16px">''' + "".join(
        f'<div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">{l}</div><div class="v">{v}</div></div>'
        for l, v in [("Catalogue Images", f"{len(meta):,}"), ("Categories", len(cats)), ("Pixels per Image", "4,096 (64 × 64)"), ("Default / Max K", f"{Kdef} / {Kmax}")]) + "</div></div>")
    html('<div class="note" style="margin-bottom:10px"><b>Steps:</b> <a href="#p1">1. Concept &amp; Search</a> · <a href="#p2">2. Why Cosine &amp; K=40?</a> · '
         '<a href="#p3">3. Confusion &amp; Errors</a> · <a href="#p4">4. Robustness Test</a></div>')
    cat_ids = meta["id"].tolist()
    cat_lab = dict(zip(meta["id"], meta["category"]))
    fmt_id = lambda i: f"{int(i):04d} ({cat_lab[i]})"
    metric_fmt = lambda k: metrics[k]

    # ===================== Step 1
    header(1, "Interactive", "Concept & Interactive Search",
           "Project a shoe image onto K principal components, reconstruct it, and retrieve the 5 closest catalogue matches.", "p1")
    html('''<div class="card"><b style="font-size:16px">PCA Search Pipeline</b><div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:6px">
      <div class="cell"><b>1. Vectorize</b>Grayscale 64×64 → 4,096-dim pixel vector x (0–255)</div>
      <div class="cell"><b>2. Project</b>z = (x − μ)V<sub>K</sub> → compress to K PC scores</div>
      <div class="cell"><b>3. Retrieve</b>Compute distance in K-dim PC space → Top 5 nearest shoes</div>
      <div class="cell"><b>4. Predict</b>Top 5 majority vote (ties broken by closest shoe)</div>
      <div class="cell"><b>5. Reconstruct</b>x̂ = μ + zV<sub>K</sub><sup>T</sup> → inspect |x − x̂|</div></div></div>''')
    with st.container(border=True):
        srcs = ["Catalogue"] + (["Self-check"] if M["sc"] is not None else []) + ["Upload"]
        # The photo-type radio sits outside the form so that changing it reruns at once
        # and only the matching picker is shown (same as the R Shiny conditional input).
        src = st.radio("Input photo", srcs, horizontal=True, key="pca_src")
        cid = scp = up = None
        with st.form("pca_search"):
            c = st.columns([2.2, 1.4, 0.8], vertical_alignment="bottom")
            if src == "Catalogue":
                cid = c[0].selectbox("Catalogue ID", cat_ids, format_func=fmt_id, key="pca_cat")
            elif src == "Self-check":
                scp = c[0].selectbox("Self-check photo", M["sc"].photo.tolist(), key="pca_sc")
            else:
                up = c[0].file_uploader("Upload image", type=["png", "jpg", "jpeg"], key="pca_up")
            K = c[1].slider("K (Number of PCs)", 1, Kmax, Kdef, key="pca_k")
            metric = c[1].selectbox("Distance metric", mk, format_func=metric_fmt, key="pca_metric")
            c[2].form_submit_button("Run search", type="primary")
        html('<p class="note">Pick the input photo type, then the photo for it. Click <b>Run search</b> to update.</p>')
        exclude, truth = None, None
        try:
            if src == "Catalogue":
                v, exclude, truth = shoe(cid), cid, cat_lab[cid]
            elif src == "Self-check":
                v = read_vec(DATA / "selfcheck" / scp)
                truth = M["sc"][M["sc"].photo == scp].category.iloc[0]
            else:
                v = read_vec(up) if up is not None else None
        except Exception:
            v = None
        if v is None:
            st.warning("Please upload an image and click Run search." if src == "Upload" else "Failed to read the image file.")
        else:
            r = search(M, v, K, metric, exclude)
            rb = clip(r["rebuilt"])
            html('<b style="font-size:16px">Original · Reconstruction · Error</b>')
            image_row([v, rb, np.abs(v - rb)], ["Original", f"Reconstruction (K={K})", "|Error| (0–128)"], [False, False, True])
            html('<b style="font-size:16px">Top 5 Matches</b>')
            t = r["top"]
            image_row([shoe(i) for i in t.id], [f"#{i:04d} {c_}  d = {d:.3f}" for i, c_, d in zip(t.id, t.category, t.distance)])
            rmse = np.sqrt(np.mean((v - rb) ** 2))
            votes = t.category.value_counts().sort_index()
            res = ("No ground-truth label (Uploaded)" if truth is None else
                   f"<b style='color:#16a34a'>Correct</b> ({truth})" if r["pred"] == truth else f"<b style='color:#dc2626'>Incorrect</b> (Actual: {truth})")
            card("Small K captures only coarse silhouettes; larger K restores finer details. Similarity search operates in the K-dimensional PC score space rather than raw pixels.",
                 [f"K={K} PCs explain <b>{pct(M['evr'][K - 1], 1)}</b> of total pixel variance → reconstruction RMSE <b>{rmse:.1f}</b> (0–255 scale).",
                  f"Top 5 votes: {', '.join(f'{k} {n}' for k, n in votes.items())} → Predicted <b>{r['pred']}</b>, {res}.",
                  f"Validation accuracy at this setting (K={K}, {metrics[metric]}) is <b>{pct(e['accuracy'][K - 1, mk.index(metric)])}</b>."])
    st.divider()

    # ===================== Step 2
    header(2, "Evaluation", "Why Cosine & K=40?",
           "Compare validation accuracy across four distance metrics and inspect how much pixel variance K components explain.", "p2")
    with st.container(border=True):
        c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
        Kev = c1.slider("Inspect K", 1, Kmax, Kdef, key="pca_kev")
        c2.markdown('<p class="note">Displays pre-computed Train (1,600) / Validation (400) results from cache (no real-time recomputation).</p>', unsafe_allow_html=True)
        A = e["accuracy"]
        ks = np.arange(1, A.shape[0] + 1)
        html('<b style="font-size:16px">Validation Accuracy by K (4 Distance Metrics)</b>')
        fig = go.Figure()
        for j, m in enumerate(mk):
            fig.add_trace(go.Scatter(x=ks, y=100 * A[:, j], name=metrics[m], mode="lines",
                                     line=dict(color=METRIC_COLS[m], width=3 if m == "cosine" else 1.5)))
        fig.add_vline(x=Kev, line=dict(dash="dot", color="gray"))
        fig.update_layout(xaxis_title="K", yaxis_title="Validation accuracy (%)", hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom"))
        plot(fig, 340, key="pca_acc")
        html('<b style="font-size:16px">Cumulative Explained Variance Ratio (EVR)</b>')
        K_ = np.arange(1, len(M["evr"]) + 1)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=K_, y=100 * M["lam"][:len(K_)] / M["total"], name="Per-PC EVR (%)", marker_color="rgba(100,116,139,0.35)"), secondary_y=True)
        fig.add_trace(go.Scatter(x=K_, y=100 * M["evr"], name="Cumulative EVR (Full 2,000)", line=dict(color="#2563eb", width=3)), secondary_y=False)
        fig.add_trace(go.Scatter(x=K_, y=100 * e["evr_train"], name="Cumulative EVR (Train 1,600)", line=dict(color="#2563eb", dash="dot")), secondary_y=False)
        fig.add_vline(x=Kev, line=dict(dash="dot", color="gray"))
        fig.update_yaxes(title_text="Cumulative EVR (%)", range=[0, 100], secondary_y=False)
        fig.update_yaxes(title_text="Per-PC (%)", showgrid=False, secondary_y=True)
        fig.update_layout(xaxis_title="K", hovermode="x unified", legend=dict(orientation="h", y=1.02, yanchor="bottom"))
        plot(fig, 320, key="pca_evr")
        bi = np.unravel_index(np.argmax(A), A.shape)
        cK = int(np.argmax(A[:, 0]))
        card("EVR = Σ<sub>k≤K</sub> λ<sub>k</sub> / Total Variance. Higher explained variance does not always improve classification, as trailing PCs often add texture noise that blurs distances.",
             [f"Accuracy at K={Kev}: " + " · ".join(f"{metrics[m]} <b>{pct(A[Kev - 1, j])}</b>" for j, m in enumerate(mk)) + ".",
              f"Overall peak: <b>{metrics[mk[bi[1]]]} at K={bi[0] + 1} ({pct(A.max())})</b>. Cosine stays stable from {pct(A[cK, 0])} (K={cK + 1}) to "
              f"{pct(A[-1, 0])} (K={A.shape[0]}, {100 * (A[-1, 0] - A[cK, 0]):+.2f}%p).",
              f"Cumulative EVR is <b>{pct(M['evr'][Kev - 1], 1)}</b> at K={Kev} vs. {pct(M['evr'][A.shape[0] - 1], 1)} at K={A.shape[0]}. Adding "
              f"{100 * (M['evr'][A.shape[0] - 1] - M['evr'][Kev - 1]):.1f}%p more variance without accuracy gains indicates trailing PCs capture fine noise rather than shape.",
              "Cosine distance compares vector direction only, making it less sensitive to overall contrast or brightness scaling."])
    st.divider()

    # ===================== Step 3
    header(3, "Error Analysis", "Confusion Matrix & Error Analysis",
           "Examine which categories overlap in PC space and inspect individual misclassified validation cases.", "p3")
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1, 1.4], vertical_alignment="bottom")
        Kc = c1.slider("K (Number of PCs)", 1, Kmax, Kdef, key="pca_kcm")
        mc = c2.selectbox("Distance metric", mk, format_func=metric_fmt, key="pca_mcm")
        j = mk.index(mc)
        Mx = e["confusion"][:, :, Kc - 1, j]
        pred = e["pred"][:, Kc - 1, j].astype(int)
        truth_v = e["val_truth"].astype(int)
        mis_i = np.where(pred != truth_v)[0]
        val_id = e["val_id"].astype(int)
        mis = pd.DataFrame({"i": mis_i, "id": val_id[mis_i], "truth": [cats[t - 1] for t in truth_v[mis_i]],
                            "pred": [cats[p - 1] for p in pred[mis_i]], "top1": e["top1"][mis_i, Kc - 1, j].astype(int),
                            "d": e["top1_dist"][mis_i, Kc - 1, j]})
        sel_i = c3.selectbox("Misclassified case (Actual → Predicted)", mis.i.tolist(),
                             format_func=lambda i: (lambda r: f"#{r.id:04d}  {r.truth} → {r.pred}")(mis[mis.i == i].iloc[0]), key="pca_mis") if len(mis) else None
        tp = np.diag(Mx)
        P = tp / np.maximum(Mx.sum(0), 1)
        R = tp / np.maximum(Mx.sum(1), 1)
        F1 = np.where(P + R > 0, 2 * P * R / np.where(P + R > 0, P + R, 1), 0)
        l, r_ = st.columns(2)
        with l:
            html('<b style="font-size:16px">Confusion Matrix (Row-Normalized, Counts Shown)</b>')
            Rn = Mx / np.maximum(Mx.sum(1, keepdims=True), 1)
            fig = go.Figure(go.Heatmap(z=Rn, x=cats, y=cats, colorscale="Blues", zmin=0, zmax=1, text=Mx.astype(int), texttemplate="%{text}",
                                       hovertemplate="Actual %{y} → Predicted %{x}<br>%{text} cases (%{z:.1%})<extra></extra>"))
            fig.update_layout(xaxis_title="Predicted", yaxis=dict(title="Actual", autorange="reversed"))
            plot(fig, 340, key="pca_cm")
        with r_:
            html('<b style="font-size:16px">Per-Category Precision / Recall / F1</b>')
            prf = pd.DataFrame({"Category": cats, "Support": Mx.sum(1).astype(int), "Precision": P.round(3), "Recall": R.round(3), "F1": F1.round(3)})
            html(table_html(prf.astype({"Precision": str, "Recall": str, "F1": str}), num_cols=("Support", "Precision", "Recall", "F1")))
        if sel_i is not None:
            s = mis[mis.i == sel_i].iloc[0]
            l, r_ = st.columns(2)
            with l:
                html('<b style="font-size:16px">Misclassification: Actual vs. Top-1 Mismatch</b>')
                a, b = shoe(s.id), shoe(s.top1)
                image_row([a, b, np.abs(a - b)], [f"Val #{s.id:04d} · Actual: {s.truth}", f"Top 1 #{s.top1:04d} · {cat_lab[s.top1]} (d={s.d:.3f})", "|Pixel Diff|"], [False, False, True])
            with r_:
                html('<b style="font-size:16px">PC1–PC2 Score Map (Train PCA)</b>')
                St, q = e["scores_train"], e["scores_val"][s.i]
                tid = e["train_id"].astype(int)
                jj = int(np.where(tid == s.top1)[0][0])
                tc = e["train_cat"].astype(int)
                fig = go.Figure()
                for ci, cn in enumerate(cats):
                    msk = tc == ci + 1
                    fig.add_trace(go.Scattergl(x=St[msk, 0], y=St[msk, 1], mode="markers", name=cn, marker=dict(size=4, opacity=0.4, color=CAT_COLS[ci]),
                                               text=[f"#{i:04d}" for i in tid[msk]], hoverinfo="text"))
                fig.add_trace(go.Scatter(x=[q[0], St[jj, 0]], y=[q[1], St[jj, 1]], mode="lines", line=dict(color="gray", dash="dot"), showlegend=False))
                fig.add_trace(go.Scatter(x=[q[0]], y=[q[1]], mode="markers", name=f"Val #{s.id:04d}", marker=dict(symbol="star", size=16, color="black")))
                fig.add_trace(go.Scatter(x=[St[jj, 0]], y=[St[jj, 1]], mode="markers", name=f"Top 1 #{s.top1:04d}", marker=dict(symbol="x", size=14, color="red")))
                fig.update_layout(xaxis_title="PC1", yaxis_title="PC2", legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
                plot(fig, 360, key="pca_score")
        off = Mx.copy()
        np.fill_diagonal(off, 0)
        w = np.unravel_index(np.argmax(off), off.shape)
        lines = [f"K={Kc}, {metrics[mc]}: Accuracy <b>{pct(tp.sum() / Mx.sum())}</b>, Macro F1 <b>{F1.mean():.3f}</b>.",
                 f"Most frequent confusion: <b>{cats[w[0]]} → {cats[w[1]]}</b> ({int(off[w])} cases). Lowest Recall: <b>{cats[int(np.argmin(R))]}</b> ({R.min():.3f}); "
                 f"Lowest Precision: <b>{cats[int(np.argmin(P))]}</b> ({P.min():.3f})."]
        if sel_i is not None:
            lines.append(f"Selected case #{s.id:04d} (Actual {s.truth} → Predicted {s.pred}): Top-1 distance {s.d:.3f}. If the star and X are close in PC1–PC2, "
                         "the error stems from similar silhouettes; if far, higher PCs (PC3+) drove the mismatch.")
        card("Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R). Off-diagonal entries in the confusion matrix reveal which category pairs overlap in PC space.", lines)
    st.divider()

    # ===================== Step 4
    header(4, "Stress Test", "Robustness Stress Test",
           "Perturb a catalogue image with brightness, noise, or spatial shifts to test how sensitive pixel-based PCA is.", "p4")
    with st.container(border=True):
        with st.form("pca_rb"):
            c = st.columns(4)
            rid = c[0].selectbox("Catalogue ID", cat_ids, format_func=fmt_id, key="pca_rbid")
            rk = c[1].slider("K (Number of PCs)", 1, Kmax, Kdef, key="pca_rbk")
            rm = c[2].selectbox("Distance metric", mk, format_func=metric_fmt, key="pca_rbm")
            br = c[3].slider("Brightness Δ", -100, 100, 0, step=10, key="pca_rbb")
            c = st.columns(4, vertical_alignment="bottom")
            ns_ = c[0].slider("Gaussian noise σ", 0, 100, 0, step=5, key="pca_rbn")
            dx = c[1].slider("Horizontal shift dx (px)", -10, 10, 0, key="pca_rbdx")
            dy = c[2].slider("Vertical shift dy (px)", -10, 10, 0, key="pca_rbdy")
            c[3].form_submit_button("Apply & compare", type="primary")
        v0 = shoe(rid)
        rng = np.random.default_rng(1)
        v1 = clip(v0 + br)
        if ns_ > 0:
            v1 = clip(v1 + rng.normal(0, ns_, v1.size))
        v1 = shift(v1, dx, dy)
        r0, r1 = search(M, v0, rk, rm, rid), search(M, v1, rk, rm, rid)
        html('<b style="font-size:16px">Original vs. Perturbed (Input & Reconstruction)</b>')
        image_row([v0, clip(r0["rebuilt"]), v1, clip(r1["rebuilt"])],
                  [f"Original (Actual: {cat_lab[rid]})", f"Rebuilt K={rk} · Pred: {r0['pred']}", "Perturbed", f"Rebuilt K={rk} · Pred: {r1['pred']}"])
        html(f'<b style="font-size:16px">Validation (n=400) Sensitivity Curves (Cosine, K={int(e["K_robust"])}, Pre-computed)</b>')
        Rb = e["robust"]
        labs = {"brightness": "Brightness Δ", "noise": "Noise σ", "shift": "Shift dx (px)"}
        fig = make_subplots(rows=1, cols=3, shared_yaxes=True)
        for ci, (t, lab) in enumerate(labs.items(), start=1):
            d = Rb[Rb.type == t]
            fig.add_trace(go.Scatter(x=d.level, y=100 * d.accuracy, name="Accuracy", legendgroup="a", showlegend=ci == 1, line=dict(color="#2563eb")), row=1, col=ci)
            fig.add_trace(go.Scatter(x=d.level, y=100 * d.kept, name="Prediction Kept", legendgroup="k", showlegend=ci == 1, line=dict(color="#E45756", dash="dash")), row=1, col=ci)
            fig.update_xaxes(title_text=lab, row=1, col=ci)
        fig.update_yaxes(title_text="%", range=[0, 100], row=1, col=1)
        fig.update_layout(legend=dict(orientation="h", y=1.05, yanchor="bottom"), hovermode="x unified")
        plot(fig, 320, key="pca_sweep")
        a, b = r0["scores"][:rk], r1["scores"][:rk]
        worst = Rb.groupby("type").kept.min()
        s2 = Rb[(Rb.type == "shift") & (Rb.level.abs() == 2)].kept.mean()
        card("Pixel-based PCA compares fixed pixel coordinates, so even a few pixels of spatial shift drastically alter the PC score vector (lack of shift invariance).",
             [f"Pixel RMSE <b>{np.sqrt(np.mean((v1 - v0) ** 2)):.1f}</b> → K={rk} PC-score cosine similarity <b>{(a @ b) / np.sqrt((a @ a) * (b @ b)):.3f}</b>, "
              f"with <b>{len(set(r0['top'].id) & set(r1['top'].id))}/5</b> Top-5 matches preserved.",
              f"Prediction: {r0['pred']} → {r1['pred']} " + ("<b style='color:#16a34a'>(Preserved)</b>" if r0["pred"] == r1["pred"] else "<b style='color:#dc2626'>(Changed)</b>"),
              f"Worst prediction retention on Validation (n=400): Brightness {pct(worst['brightness'], 1)} · Noise {pct(worst['noise'], 1)} · Shift {pct(worst['shift'], 1)}. "
              f"Even a 2px shift drops retention to {pct(s2, 1)}.",
              "Potential fixes: bounding-box alignment, shift data augmentation, or shift-invariant features (e.g., CNN, HOG)."])
