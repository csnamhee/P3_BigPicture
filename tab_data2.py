"""Data 2 tab: night light images of Seoul (2018-2023), ported from R/tab_data2.R.

Heavy work (long pixel table, clustering, silhouette, PCA, random-forest comparison) was done
before the app, and only the stored results are read here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import DATA, html, insight, plot, table_html, load_rds

FEAT = {"Average": "poly_mean", "Median": "poly_median", "Brightest pixel": "poly_max", "Spread": "poly_sd"}
FEAT_DESC = {"poly_mean": "How active the whole district is.", "poly_median": "The usual brightness.",
             "poly_max": "How strong the busiest spot is.", "poly_sd": "How uneven the activity is."}
FEAT_SHORT = {"poly_mean": "Average", "poly_median": "Median", "poly_max": "Brightest", "poly_sd": "Spread"}
TXT = {
    "s1": dict(look="Find where the brightest and the darkest tiles are. Check if the bright part is at the center of the tile or spreads to the edge. See what changes when the color range changes.",
               see=["With the same color range for all districts, Jung-gu, Yongsan-gu and Seongdong-gu look the brightest.",
                    "With each district's own range, only a few pixels are very bright inside districts such as Jung-gu, Jongno-gu, Yongsan-gu, Dongdaemun-gu, Seongbuk-gu and Seongdong-gu."],
               learned=["Average brightness alone cannot fully describe a district's night light pattern.",
                        "The location and concentration of bright areas also differ between districts.",
                        "Night light should be considered not only as an average value but also through measures that capture the intensity and distribution of bright areas."],
               nxt="Average brightness alone may not be enough. How about other statistical measures?"),
    "s2": dict(look="See where each district is on the axis (check the rank). See if the dots of a district are close together or spread out. Compare the average and the median. In the rank lines, find districts whose line moves a lot between features.",
               see=["Ordered by average brightness, Jung-gu is the highest and Dobong-gu is the lowest.",
                    "Ordered by median, Jung-gu is the highest and Gangbuk-gu is the lowest.",
                    "Ordered by the brightest pixel, Jung-gu is the highest and Dobong-gu is the lowest.",
                    "Ordered by spread, Jung-gu is still the highest and Dongdaemun-gu is the lowest."],
               learned=["Jung-gu is first in all features, and the lowest ranks change with the feature. The top is stable and the bottom is unstable.",
                        "A district with high overall brightness does not necessarily have the brightest individual areas or the greatest variation.",
                        "Average, median, maximum brightness, and spread provide different information. These summary measures should be considered when choosing how to represent night light in the forecast model."],
               nxt="Summary statistics capture too different aspects, but what about the full pixel data?"),
    "s3": dict(look="Look at which districts join first (low on the tree) and how tall the last joins are. Compare the mean silhouette scores and group sizes for k = 2 to 6.",
               see=["The 25 districts of Seoul are divided into 6 clusters, with Group 2 being the largest (10 districts).",
                    "Jongno-gu and Seongbuk-gu each form an individual cluster.",
                    "The highest silhouette score is at k = 2 (0.1307), indicating that it has the best clustering performance among the tested options."],
               learned=["Districts with similar overall brightness do not always have similar spatial patterns.",
                        "The high-dimensional pixel data may contain complex brightness patterns that are difficult to separate through clustering, motivating further dimensionality reduction using PCA."],
               nxt="The full pixel data does not produce clearly separated district groups. Can we summarize its main patterns into fewer variables?"),
}
DARK3 = {2: ["#E16A86", "#00AD9A"], 3: ["#E16A86", "#50A315", "#009ADE"], 4: ["#E16A86", "#AA9000", "#00AA5A", "#00A6CA"],
         5: ["#E16A86", "#B88A00", "#50A315", "#00AD9A", "#9183E6"], 6: ["#E16A86", "#B88A00", "#50A315", "#00AD9A", "#009ADE", "#C86DD7"]}


@st.cache_resource(show_spinner=False)
def data():
    pre = load_rds("night_light_precomputed")
    feat = pd.read_csv(DATA / "night_light_features.csv", dtype={"SIG_CD": str}, encoding="utf-8-sig")
    pca = load_rds("night_light_pca")
    ev = load_rds("night_light_rf_validation")
    ev = ev[~ev.Model.astype(str).str.startswith("M1 + pixel mean")]
    return pre, feat, pca, ev


def header(n, tag, title, lede=None, anchor=None):
    html(f'<a name="{anchor}"></a><div class="eb">STEP {n} · {tag}</div><div class="step-title">{title}</div>'
         + (f'<div class="en" style="font-style:normal">{lede}</div>' if lede else ""))


def dendro_coords(merge, height, order):
    """R hclust -> line segments of the dendrogram (leaves at x = 1..n in plotting order)."""
    n = len(order)
    xpos = {int(o): i + 1 for i, o in enumerate(order)}          # leaf id (1-based) -> x
    nodes = {}
    segs = []
    for i, (a, b) in enumerate(merge.astype(int)):
        pts = []
        for c in (a, b):
            pts.append((xpos[-c], 0.0) if c < 0 else nodes[c])
        h = float(height[i])
        (x1, y1), (x2, y2) = pts
        segs += [((x1, y1), (x1, h)), ((x2, y2), (x2, h)), ((x1, h), (x2, h))]
        nodes[i + 1] = ((x1 + x2) / 2, h)
    return segs


def render():
    pre, feat, pca, ev = data()
    meta = pre["meta"]
    years = sorted(meta.year.unique())
    dists = sorted(meta.district_en.unique())
    npix, win, nimg = int(pre["npix"]), int(pre["win"]), int(pre["nimg"])
    html(f'''<div class="hero"><div class="eb">DATA 2</div><h1>Night Light Images</h1>
      <p style="max-width:640px">Same company, same desk. In the drawer you find photos of Seoul at night, a sign of how active each district is. We turn the photos into model inputs and test whether they improve the parcel forecast. In what form does night light help predict parcel volume?</p>
      <div class="kpis" style="margin-top:16px">''' + "".join(
        f'<div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">{l}</div><div class="v">{v}</div></div>'
        for l, v in [("Images", nimg), ("Districts", len(dists)), ("Pixels per image", npix), ("Years", f"{min(years)} to {max(years)}")]) + "</div></div>")
    html('<div class="note" style="margin-bottom:10px"><b>Steps:</b> ' + " · ".join(
        f'<a href="#d2s{i}">{i}. {n}</a>' for i, n in enumerate(["Project 1 feedback", "Look at photos", "Image features", "Groups of districts",
                                                                 "From pixels to scores", "Test against M1", "Future research"])) + "</div>")

    # ---------------- Step 0
    header(0, "Context", "Reflection of Project 1 feedback", "The calendar told you when it gets busy. Now, which districts are busy by nature?", "d2s0")
    html(f'''<div class="card"><p>Before you start, remember what your reviewer said about Project 1. Night light is a clue, not proof.</p>
      <div style="display:grid;grid-template-columns:1fr 40px 1fr;gap:8px;align-items:center">
        <div class="eb">WHAT THE FEEDBACK POINTED OUT</div><div></div><div class="eb">WHAT WE DO ABOUT IT</div>
        <div class="cell" style="border-top-color:#9ca3af">Night light is not direct evidence of logistics infrastructure.</div>
        <div style="text-align:center;font-size:20px">→</div>
        <div class="cell"><b style="font-size:14px;color:#111827">Right, it is not direct evidence.</b>Night light is a clue. We test whether it helps forecast parcels in Step 5.</div></div></div>
      <div class="card"><p><b style="display:inline">What night light means here: </b>how active a district is at night.</p>
        <span class="fact">{nimg} images (25 districts x 6 years)</span><span class="fact">{npix} pixels per image ({win} x {win})</span>
        <span class="fact">One pixel = one number (average brightness at night)</span></div>''')
    st.divider()

    # ---------------- Step 1
    header(1, "EDA", "Look at the photos first", "Before any numbers, which districts glow, and where inside them?", "d2s1")
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 1.3, 2], vertical_alignment="center")
        yr = c1.radio("Year", years, index=len(years) - 1, horizontal=True, key="d2_s1_year")
        own = c2.radio("Color range", ["Same for all districts", "Each district's own"], key="d2_s1_range") == "Each district's own"
        c3.markdown('<p class="note">Same range: compare brightness between districts. Own range: see where the bright part is inside each district.</p>', unsafe_allow_html=True)
        long = pre["long"]
        df = long[long.year == yr]
        tiles = list(dict.fromkeys(df.tile))
        col = "value_rel" if own else "value"
        zmax = 1 if own else float(pre["cap"])
        fig = make_subplots(rows=5, cols=5, subplot_titles=tiles, horizontal_spacing=0.02, vertical_spacing=0.05)
        for i, t in enumerate(tiles):
            g = df[df.tile == t].pivot(index="row", columns="col", values=col)
            fig.add_trace(go.Heatmap(z=g.values, colorscale="Magma", zmin=0, zmax=zmax, showscale=(i == 0),
                                     colorbar=dict(title="Relative<br>brightness" if own else "Brightness", len=0.6),
                                     hovertemplate=f"{t}<br>row %{{y}}, col %{{x}}<br>{'Relative brightness' if own else 'Brightness'} %{{z:.2f}}<extra></extra>"),
                          row=i // 5 + 1, col=i % 5 + 1)
        fig.update_xaxes(showticklabels=False, showgrid=False, constrain="domain")
        fig.update_yaxes(showticklabels=False, showgrid=False, autorange="reversed", scaleanchor="x", constrain="domain")
        for i in range(25):
            fig.layout[f"yaxis{'' if i == 0 else i + 1}"].scaleanchor = f"x{'' if i == 0 else i + 1}"
        fig.update_annotations(font_size=10)
        l, m, r = st.columns([1, 3, 1])
        with m:
            plot(fig, 820, key="d2_gallery")
        t = TXT["s1"]
        insight(t["look"], t["see"], t["learned"], t["nxt"])
    st.divider()

    # ---------------- Step 2
    header(2, "EDA", "Turn each photo into a few numbers", "A manager needs numbers to compare 25 districts. Each feature tells a different story.", "d2s2")
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 2, 1.4])
        lab = c1.selectbox("Feature", list(FEAT), key="d2_s2_feat")
        f = FEAT[lab]
        ys = c2.multiselect("Years", years, default=years, key="d2_s2_years")
        c3.markdown(f'<div class="eb">What it means</div>{FEAT_DESC[f]}', unsafe_allow_html=True)
        if not ys:
            st.warning("Select at least one year.")
        else:
            df = feat[feat.year.isin(ys)].copy()
            df["value"] = df[f]
            order = df.groupby("district_en").value.mean().sort_values()
            yc = dict(zip(years, pc.sample_colorscale("Viridis", np.linspace(0, 1, len(years)))))
            l, r = st.columns([1, 1.6])
            with l:
                lv = list(order.index[::-1])
                df["rank"] = df.district_en.map({d: i + 1 for i, d in enumerate(lv)})
                tb = df.sort_values(["rank", "year"])
                out = pd.DataFrame({"Rank": tb["rank"].astype(str), "District": np.where(tb.district_en.duplicated(), "", tb.district_en),
                                    "Year": tb.year.astype(str), FEAT_SHORT[f]: tb.value.map(lambda x: f"{x:.2f}")})
                html('<div style="max-height:700px;overflow:auto">' + table_html(out, num_cols=(FEAT_SHORT[f],)) + "</div>")
                dl = feat[["district_en", "year", "poly_mean", "poly_median", "poly_max", "poly_sd"]]
                dl.columns = ["District", "Year", "Average", "Median", "Brightest pixel", "Spread"]
                st.download_button("Download CSV", dl.to_csv(index=False).encode("utf-8"), "night_light_features.csv", "text/csv", key="d2_dl")
                html('<p class="note">One row is one district and one year. Same order as the plot. Rank 1 has the highest average over the selected years.</p>')
            with r:
                fig = go.Figure()
                lo, hi = df.groupby("district_en").value.min(), df.groupby("district_en").value.max()
                for d in order.index:
                    fig.add_trace(go.Scatter(x=[lo[d], hi[d]], y=[d, d], mode="lines", line=dict(color="#d1d5db", width=3), hoverinfo="skip", showlegend=False))
                for y in years:
                    s = df[df.year == y]
                    if s.empty:
                        continue
                    fig.add_trace(go.Scatter(x=s.value, y=s.district_en, mode="markers", name=str(y), marker=dict(size=10, color=yc[y]),
                                             customdata=np.stack([s.year, s.poly_mean, s.poly_median, s.poly_max, s.poly_sd], axis=1),
                                             hovertemplate=f"<b>%{{y}}</b> %{{customdata[0]}}<br>{lab} <b>%{{x:.2f}}</b><br>Average %{{customdata[1]:.2f}} | Median %{{customdata[2]:.2f}}<br>Brightest %{{customdata[3]:.2f}} | Spread %{{customdata[4]:.2f}}<extra></extra>"))
                fig.update_layout(xaxis_title=lab, yaxis=dict(categoryorder="array", categoryarray=list(order.index)), legend=dict(title="Year"))
                plot(fig, 760, key="d2_dots")
            html('<h4 style="margin-top:12px">Rank by feature</h4><p class="note">One line is one district. Rank 1 is the highest value. A line that goes up or down a lot means the district\'s rank changes a lot when the feature changes. It uses the years selected above.</p>')
            c1, c2 = st.columns([1.3, 2])
            hl = c1.multiselect("Highlight districts", dists, key="d2_s2_hl", placeholder="Pick one or more districts")
            c2.markdown('<p class="note">Color shows the rank change: the largest rank minus the smallest rank across the four features.</p>', unsafe_allow_html=True)
            rk = []
            for j, (lb, col_) in enumerate(FEAT.items(), start=1):
                v = df.groupby("district_en")[col_].mean()
                rr = (-v).rank(method="min").astype(int)
                rk.append(pd.DataFrame({"district": v.index, "fx": j, "feature": FEAT_SHORT[col_], "value": v.values, "rank": rr.values}))
            rk = pd.concat(rk)
            rk["change"] = rk.groupby("district")["rank"].transform(lambda r: r.max() - r.min())
            cmax = max(rk.change.max(), 1)
            fig = go.Figure()
            for d, g in rk.groupby("district"):
                g = g.sort_values("fx")
                colr = pc.sample_colorscale("Plasma", [0.85 * g.change.iloc[0] / cmax])[0]
                on = d in hl
                wdt, op = (3.5, 1) if (hl and on) else ((1, 0.35) if hl else (1.8, 0.85))
                fig.add_trace(go.Scatter(x=g.fx, y=g["rank"], mode="lines+markers", line=dict(color=colr, width=wdt), opacity=op, showlegend=False,
                                         marker=dict(size=7), customdata=np.stack([g.feature, g.value, g.change], axis=1),
                                         hovertemplate=f"<b>{d}</b><br>%{{customdata[0]}}: rank <b>%{{y}}</b> (value %{{customdata[1]:.2f}})<br>Rank change %{{customdata[2]}}<extra></extra>"))
                fig.add_annotation(x=1, y=g[g.fx == 1]["rank"].iloc[0], text=d, xanchor="right", xshift=-8, showarrow=False, font=dict(size=10), opacity=op)
                fig.add_annotation(x=4, y=g[g.fx == 4]["rank"].iloc[0], text=d, xanchor="left", xshift=8, showarrow=False, font=dict(size=10), opacity=op)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False,
                                     marker=dict(colorscale=[[0, pc.sample_colorscale("Plasma", [0])[0]], [1, pc.sample_colorscale("Plasma", [0.85])[0]]],
                                                 cmin=0, cmax=cmax, color=[0], showscale=True, colorbar=dict(title="Rank change<br>(max - min)"))))
            fig.update_layout(xaxis=dict(tickvals=[1, 2, 3, 4], ticktext=list(FEAT_SHORT.values()), range=[-0.3, 5.3], showgrid=False),
                              yaxis=dict(title="Rank (1 = highest)", autorange="reversed", tickvals=[1, 5, 10, 15, 20, 25]))
            plot(fig, 640, key="d2_rank")
        t = TXT["s2"]
        insight(t["look"], t["see"], t["learned"], t["nxt"])
    st.divider()

    # ---------------- Step 3
    header(3, "EDA", "Can you sort districts into groups from the photos alone?", "A photo has 625 pixels, so we look at all of them at once.", "d2s3")
    with st.container(border=True):
        html('<h4>Can districts be grouped?</h4><p class="note">Average the six yearly images per district, keeping all 625 pixel positions. This gives each district one long-term profile. '
             'Use Euclidean distance on unscaled pixels and Ward.D2 hierarchical clustering. Compare mean silhouette scores for k = 2 to 6. Scores near zero mean weak separation.</p>')
        kvals = [int(k) for k in pre["s3_k_values"]]
        c1, c2 = st.columns([2, 2])
        k = c1.radio("Number of groups (k) drawn on the tree", kvals, index=kvals.index(int(pre["s3_best_k"])), horizontal=True, key="d2_s3_k")
        c2.markdown('<p class="note">The colored boxes on the tree are the groups. The table shows how well each k separates the districts.</p>', unsafe_allow_html=True)
        l, r = st.columns([1, 1.3])
        with l:
            a = pre["s3_silhouette"]
            html(table_html(pd.DataFrame({"k": a.k, "Mean silhouette": a.silhouette.map(lambda x: f"{x:.4f}"),
                                          "Districts per group": a.sizes, "Negative scores": a.negative})))
            html('<p class="note" style="margin-top:8px">Silhouette runs from -1 to 1. Close to 1 means districts sit clearly in their own group. Close to 0 means groups overlap.</p>')
            det = pre["s3_details"][str(k)]
            html(f'<div class="card"><b>Groups when k = {k}</b>' + "".join(
                f'<div><b style="display:inline">Group {g} ({len(m)}): </b>{", ".join(sorted(m))}</div>'
                for g, m in ((g, det[det.cluster == g].district.tolist()) for g in sorted(det.cluster.unique()))) + "</div>")
        with r:
            tr = pre["s3_tree"]
            order = [int(o) for o in tr["order"]]
            labels = list(tr["labels"])
            heights = np.asarray(tr["height"], dtype=float)
            segs = dendro_coords(np.asarray(tr["merge"]), heights, order)
            fig = go.Figure()
            xs, ys_ = [], []
            for (x0, y0), (x1, y1) in segs:
                xs += [x0, x1, None]
                ys_ += [y0, y1, None]
            fig.add_trace(go.Scatter(x=xs, y=ys_, mode="lines", line=dict(color="#111827", width=1.2), hoverinfo="skip", showlegend=False))
            # rect.hclust: box each of the k groups up to the middle of the k-th and (k-1)-th last merge heights
            n = len(order)
            top = (heights[n - k - 1] + heights[n - k]) / 2
            lab_ord = [labels[o - 1] for o in order]
            cl = dict(zip(det.district, det.cluster))
            pal = DARK3.get(k, DARK3[6])
            groups_seen, start = [], 0
            for i in range(1, n + 1):
                if i == n or cl[lab_ord[i]] != cl[lab_ord[start]]:
                    gi = len(groups_seen)
                    groups_seen.append(cl[lab_ord[start]])
                    fig.add_shape(type="rect", x0=start + 0.6, x1=i + 0.4, y0=-heights.max() * 0.01, y1=top,
                                  line=dict(color=pal[gi % len(pal)], width=2))
                    start = i
            fig.update_layout(title=f"Hierarchical clustering of 25 districts (k = {k})",
                              xaxis=dict(tickvals=list(range(1, n + 1)), ticktext=lab_ord, tickangle=-90, showgrid=False),
                              yaxis=dict(title="Height (distance between groups)", rangemode="tozero"))
            plot(fig, 500, key="d2_tree")
        t = TXT["s3"]
        insight(t["look"], t["see"], t["learned"], t["nxt"])
    st.divider()

    # ---------------- Step 4
    header(4, "Feature Engineering", "From pixels to scores", "PCA turns each district's 625 pixel values into a set of forecast inputs.", "d2s4")
    with st.container(border=True):
        html("<h4>How many image scores should we keep?</h4>")
        fy = [int(y) for y in pca["fit_years"]]
        html(f"<p>Each pixel was centered using its mean across the {int(pca['n_fit'])} training images ({min(fy)}–{max(fy)}). Brightness stayed in its original units.</p>")
        curve = pca["variance_curve"]
        ks = [int(x) for x in pca["candidate_k"]]
        curve = curve[curve.k <= max(ks)]
        marks = curve[curve.k.isin(ks)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve.k, y=curve.cumulative_pct, mode="lines", line=dict(color="#41516a", width=2.5), showlegend=False,
                                 hovertemplate="K = %{x}<br>%{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=marks.k, y=marks.cumulative_pct, mode="markers+text", marker=dict(color="#216a77", size=10), showlegend=False,
                                 text=marks.cumulative_pct.map(lambda v: f"{v:.2f}%"), textposition="top center", textfont=dict(color="#124c55"), hoverinfo="skip"))
        fig.update_layout(xaxis=dict(title="Number of image scores (K)", tickvals=ks, range=[-0.8, max(ks) + 0.8], showgrid=False),
                          yaxis=dict(title="Cumulative explained variance", range=[0, 105], tickvals=list(range(0, 101, 20)), ticksuffix="%"))
        plot(fig, 330, key="d2_var")
        share = [float(curve[curve.k == kk].cumulative_pct.iloc[0]) for kk in (1, 3, 9, 14)]
        html(f'<p class="note">PC1 captures {share[0]:.2f}% of the image variation. The first 3, 9 and 14 PCs together capture {share[1]:.2f}%, {share[2]:.2f}% and {share[3]:.2f}%. '
             'Step 5 compares these four choices against M1 (K = 0), the model selected in Data 1.</p>')
        st.divider()
        html("<h4>Where does each image pattern appear?</h4>")
        pcs = [f"PC{i}" for i in range(1, pca["loadings"].shape[1] + 1)]
        sc = pca["scores"]
        with st.form("d2_s4"):
            c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
            pcn = c1.selectbox("Pattern", pcs, key="d2_s4_pc")
            iy = c2.selectbox("Image year (score table only)", sorted(sc.image_year.unique()), key="d2_s4_year")
            c3.form_submit_button("Apply")
        _, l, r, _ = st.columns([0.3, 1.2, 0.8, 0.3], gap="large")   # plot and table as one centered pair
        with l:
            w = pca["loadings"][:, pcs.index(pcn)]
            grid = w.reshape(25, 25, order="F")          # pixel i -> row i%25, col i//25 (R expand.grid order)
            lim = np.abs(w).max()
            fig = go.Figure(go.Heatmap(z=grid, colorscale=[[0, "#315caa"], [0.5, "white"], [1, "#bf491c"]], zmin=-lim, zmax=lim,
                                       colorbar=dict(title="Weight"), hovertemplate="row %{y}, col %{x}<br>weight %{z:.3f}<extra></extra>"))
            fig.update_layout(title=f"{pcn} pixel weights", xaxis=dict(showgrid=False, constrain="domain"),
                              yaxis=dict(autorange="reversed", scaleanchor="x", showgrid=False, constrain="domain"))
            plot(fig, 340, key="d2_load")
        with r:
            rows = sc[sc.image_year == iy].sort_values(pcn, ascending=False)
            html('<div style="max-height:340px;overflow:auto">' + table_html(pd.DataFrame({"District": rows.district_en, "Score": rows[pcn].map(lambda x: f"{x:.2f}")}), num_cols=("Score",)) + "</div>")
        html('<p class="note">Stronger colors show larger absolute pixel weights. PC1 and PC2 give the most weight to different parts of the image. The table shows how strongly each district matches the selected pattern.</p>')
    st.divider()

    # ---------------- Step 5
    header(5, "Model Evaluation", "Do the image scores improve M1?", "Choose K on 2022 validation data. Test that choice on 2023 data.", "d2s5")
    with st.container(border=True):
        html("<p>M1 uses past parcel volume and calendar information. For each district and month, the augmented models also use scores from the previous year's image.</p>")
        per = st.radio("Evaluation period", ["2022 validation", "2023 test"], index=1, horizontal=True, key="d2_s5_year")
        y = int(per[:4])
        rows = ev[ev.Year == y].reset_index(drop=True)
        base = float(rows[rows.Model == "M1 (K=0)"].MAE.iloc[0])
        low = rows.MAE.min()
        tag = "Lowest test MAE" if y == 2023 else "Lowest validation MAE"
        fmt = lambda x: f"{x:,.0f}"
        out = pd.DataFrame({"Model": [m + (f' <span class="dep">{tag}</span>' if v == low else "") for m, v in zip(rows.Model, rows.MAE)],
                            "MAE": rows.MAE.map(fmt), "Holiday MAE": rows.Holiday_MAE.map(fmt),
                            "Other months MAE": rows.Nonholiday_MAE.map(fmt), "ΔMAE vs M1": (rows.MAE - base).map(fmt)})
        html(table_html(out, num_cols=("MAE", "Holiday MAE", "Other months MAE", "ΔMAE vs M1"), highlight_rows={int(rows.MAE.idxmin())}))
        html('<p class="note" style="margin-top:8px">Each year has 600 forecasts (25 districts × 2 directions × 12 months). MAE is measured in parcels. ΔMAE = model MAE − M1 MAE for the same year. Negative values indicate lower error.</p>')
        pcs_ = rows[rows.Model.str.startswith("M1 + PCA")]
        best = pcs_.loc[pcs_.MAE.idxmin()]
        finding = ("Adding night-light PCA scores to the random forest did not reduce M1’s overall MAE." if best.MAE >= base
                   else "Adding night-light PCA scores to the random forest reduced M1’s overall MAE.")
        html(f'<p><strong>{finding}</strong> In {y}, M1 averaged {fmt(base)} parcels of absolute error per forecast. The best PCA model ({best.Model}) averaged {fmt(best.MAE)}.</p>')
    st.divider()

    # ---------------- Step 6
    header(6, "Outlook", "Future research", anchor="d2s6")
    html('''<div class="ins"><div class="ins-grid">
      <div class="cell"><b style="font-size:15px;color:#111827">Local business activity</b><p>Digital goods and appliances accounted for a large share of Yongsan-gu’s outbound parcels. Could the mix of local businesses help predict which goods a district ships?</p>
        Find data that show which types of businesses are most common in each district, or use existing data to estimate the share of each business type.</div>
      <div class="cell"><b style="font-size:15px;color:#111827">Interest rates and parcel demand</b><p>A change in borrowing costs may affect household purchases. Could recent interest rate changes help predict next month’s parcel arrivals?</p>
        Add the previous month’s change in the Bank of Korea base rate to M1. Compare inbound MAE with the original model over the same forecast months.</div></div></div>''')
