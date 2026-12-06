"""Data 1 tab, Step 5 Forecast (pre-computed results only), ported from R/step5_forecast.R."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import html, plot, step_header, table_html
from data1_base import GROUP_COLORS, MODEL_COLORS, MODELS, MONTH_ABB, PERIOD_COLORS, PERIODS, forecast, num


def render():
    res = forecast()
    step_header(5, "Forecast", "Forecast: Which forecast tool do you trust?", "Put the three items together: five forecast tools", anchor="d1s5")

    # 1. model line-up
    fs = res["meta"]["feature_sets"]
    item_vars = res["meta"]["item_map"]["var"].tolist()
    has = lambda m, vs: "" if m == "Baseline" else ("✓" if all(v in fs[m] for v in vs) else "")
    lineup = pd.DataFrame({
        "Model": MODELS,
        "Past volume": [has(m, ["lag1", "roll3_mean", "lag12"]) for m in MODELS],
        "Calendar": [has(m, ["n_weekdays", "n_holidays", "n_pre_festival_days"]) for m in MODELS],
        "Warehouse area": [has(m, ["warehouse_area_m2"]) for m in MODELS],
        "Item mix": [has(m, item_vars) for m in MODELS],
        "# Inputs": ["–" if m == "Baseline" else str(len(fs[m])) for m in MODELS],
        "Description": ["Same month last year (benchmark)", "Random Forest, core inputs", "M1 + warehouse area",
                        "M1 + item mix", "M1 + warehouse area + item mix"]})
    with st.container(border=True):
        html("<p>Five models forecast next month's total parcel volume for each of Seoul's 25 districts × 2 tasks (Inbound / Outbound). "
             "They are compared on month-by-month forecasts for January–December 2023 (trained on 2018–2022; all results pre-computed).</p>")
        html(table_html(lineup))
        html('<p class="note" style="margin-top:8px">Past volume = previous month, 3-month average, same month last year. '
             'Calendar = weekdays, public holidays, days in the 14-day window before Seollal/Chuseok. '
             'Item mix = share of each of 11 item categories over the previous 12 months.</p>')

    # 2. error comparison (5-1)
    with st.container(border=True):
        html('<div class="eb" style="margin-bottom:6px">5-1 · FORECAST ERROR BY MODEL (2023)</div>')
        c1, c2 = st.columns(2)
        scope = c1.radio("Scope", ["All (combined)", "Inbound", "Outbound"], horizontal=True, key="s5_scope")
        metric = c2.radio("Chart metric", ["WAPE (%)", "MAE (parcels)"], horizontal=True, key="s5_metric")
        metric = "WAPE" if metric.startswith("WAPE") else "MAE"
        d = res["error_summary"] if scope.startswith("All") else res["error_by_direction"][res["error_by_direction"].direction == scope]
        dp = d[d.period == "Overall"].set_index("model").reindex(MODELS).reset_index()
        tbl = pd.DataFrame({"Model": dp.model, "MAE (parcels)": dp.MAE.map(num), "WAPE": dp.WAPE.map(lambda x: f"{x:.2f}%")})
        best = {(int(dp.MAE.idxmin()), "MAE (parcels)"), (int(dp.WAPE.idxmin()), "WAPE")}
        wmax = max(res["error_summary"].WAPE.max(), res["error_by_direction"].WAPE.max()) * 1.15
        l, r = st.columns([1, 2.2], vertical_alignment="center")
        l.markdown(table_html(tbl, num_cols=("MAE (parcels)", "WAPE"), best_cells=best), unsafe_allow_html=True)
        fig = go.Figure()
        for p in PERIODS:
            x = d[d.period == p].set_index("model").reindex(MODELS)
            lab = x[metric].map(lambda v: f"{v:.1f}%") if metric == "WAPE" else x[metric].map(num)
            fig.add_trace(go.Bar(x=MODELS, y=x[metric], name=p, marker_color=PERIOD_COLORS[p], text=lab, textposition="outside",
                                 cliponaxis=False, hovertemplate=f"%{{x}} · {p}<br>{metric}: %{{text}}<extra></extra>"))
        fig.update_layout(barmode="group", yaxis=dict(title="WAPE (%)" if metric == "WAPE" else "MAE (parcels)",
                                                      range=[0, wmax if metric == "WAPE" else d[metric].max() * 1.15]),
                          legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
        with r:
            plot(fig, 340, key="s5_err_plot")
        html('<p class="note">Table = whole of 2023. WAPE = Σ|actual − forecast| / Σ actual × 100. Green = lowest error in the column. '
             'The chart also splits holiday months (months containing Seollal or Chuseok day: 2023-01, 2023-09) from the other months. '
             'The WAPE axis is fixed across All / Inbound / Outbound so the bars can be compared.</p>')

    # 3. variable importance (5-2)
    with st.container(border=True):
        html('<div class="eb" style="margin-bottom:6px">5-2 · VARIABLE IMPORTANCE (PERMUTATION)</div>')
        c1, c2, c3 = st.columns([1, 1, 2])
        m = c1.selectbox("Model", MODELS[1:], index=0, key="s5_vi_model")
        dr = c2.radio("Direction", ["Inbound", "Outbound"], horizontal=True, key="s5_vi_dir")
        c3.markdown('<p class="note">Importance is rescaled to sum to 100% within each model and direction. Baseline has no input variables, so it is not shown.</p>', unsafe_allow_html=True)
        vi = res["var_importance"]
        v = vi[(vi.model == m) & (vi.direction == dr)].sort_values("importance_pct")
        fig = go.Figure()
        for g, col in GROUP_COLORS.items():
            x = v[v.group_en == g]
            if len(x):
                fig.add_trace(go.Bar(x=x.importance_pct, y=x.variable_en, orientation="h", name=g, marker_color=col,
                                     hovertemplate="%{y}<br>Share of importance: %{x:.1f}%<extra></extra>"))
        fig.update_layout(xaxis_title="Share of importance (%)", yaxis=dict(categoryorder="array", categoryarray=v.variable_en.tolist()),
                          legend=dict(orientation="h", x=0, y=-0.15, yanchor="top"))
        plot(fig, 460 if len(v) > 8 else 380, key="s5_vi_plot")

    # 4. hit counts (5-3)
    with st.container(border=True):
        html('<div class="eb" style="margin-bottom:6px">5-3 · HOW MANY OF THE ACTUAL TOP 5 DID EACH MODEL CATCH? (MONTHLY HITS)</div>')
        hs = res["hit_summary"].set_index("model").reindex(MODELS).reset_index()
        tbl = pd.DataFrame({"Model": hs.model,
                            "Total hits (12 mo)": [f"{int(a)} / {int(b) * 5}" for a, b in zip(hs.total_hits, hs.months)],
                            "Avg / month": hs.mean_hits.map(lambda x: f"{x:.2f}"),
                            "vs. random": hs.lift_vs_random.map(lambda x: f"{x:.1f}×")})
        top = hs.total_hits.max()
        hl = {i for i, v in enumerate(hs.total_hits) if v == top}
        l, r = st.columns([1, 2.2], vertical_alignment="center")
        l.markdown(table_html(tbl, num_cols=("Total hits (12 mo)", "Avg / month", "vs. random"), highlight_rows=hl)
                   + '<p class="note" style="margin-top:6px">Blue rows: the two models with the most hits, the candidates for Step 6.</p>',
                   unsafe_allow_html=True)
        hc = res["hit_counts"].copy()
        hc["mon"] = hc.ym.str[5:7].astype(int).map(lambda i: MONTH_ABB[i - 1])
        rnd = res.get("random_hit_expected", 0.5)
        fig = go.Figure()
        for mm in MODELS:
            x = hc[hc.model == mm].set_index("mon").reindex(MONTH_ABB)
            fig.add_trace(go.Bar(x=MONTH_ABB, y=x.hits, name=mm, marker_color=MODEL_COLORS[mm],
                                 hovertemplate=f"%{{x}} 2023 · {mm}<br>Hits: %{{y}} / 5<extra></extra>"))
        fig.add_trace(go.Scatter(x=[MONTH_ABB[0], MONTH_ABB[-1]], y=[rnd, rnd], mode="lines", name=f"Random pick ({rnd:.1f})",
                                 line=dict(dash="dash", color="#d62728", width=2), hoverinfo="skip"))
        fig.add_hline(y=rnd, line=dict(dash="dash", color="#d62728", width=2))
        fig.update_layout(barmode="group", xaxis=dict(title="Month (2023)", type="category", categoryorder="array", categoryarray=MONTH_ABB),
                          yaxis=dict(title="Hits (0–5)", range=[0, 5.2], dtick=1),
                          legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
        with r:
            plot(fig, 340, key="s5_hit_plot")
        html('<p class="note">A model\'s top 5 = the 5 district × direction pairs with the largest expected increase (forecast − average actual volume of the previous 3 months); '
             'Step 6 turns this list into a staffing plan. Hits = overlap between a model\'s top 5 and the actual top 5 among all 50 pairs. '
             'Picking 5 at random gives 5 × 5 / 50 = 0.5 hits on average.</p>')

    # 6. how to read + summary
    es = res["error_summary"]
    w = lambda m, p="Overall": float(es[(es.model == m) & (es.period == p)].WAPE.iloc[0])
    rf = MODELS[1:]
    best = min(rf, key=w)
    base_w, best_w = w("Baseline"), w(best)
    ratio = best_w / base_w
    ratio_txt = "about half" if abs(ratio - 0.5) < 0.05 else f"about {ratio * 100:.0f}%"
    extra = ["M2-1", "M2-2", "M3"]
    diff = {m: w(m) - w("M1") for m in extra}
    if all(v >= 0 for v in diff.values()):
        extra_txt = (f"Adding warehouse area and/or past item mix (M2-1, M2-2, M3) raised WAPE by {min(diff.values()):.2f}–{max(diff.values()):.2f} pp "
                     "versus M1, so the extra inputs did not improve accuracy.")
    else:
        b = [m for m in extra if diff[m] < 0]
        extra_txt = f"Among the extended models, {', '.join(b)} beat M1 ({', '.join(f'{m} {diff[m]:+.2f} pp' for m in b)})."
    fest_txt = f"{best}'s WAPE is {w(best, 'Holiday months'):.2f}% in holiday months and {w(best, 'Non-holiday months'):.2f}% in non-holiday months."
    vi = res["var_importance"][res["var_importance"].model == best]
    past_share = vi.assign(p=vi.importance_pct * (vi.group_en == "Past volume")).groupby("direction")["p"].sum().mean()
    hs = res["hit_summary"]
    rnd = res.get("random_hit_expected", 0.5)
    base_hits = int(hs[hs.model == "Baseline"].total_hits.iloc[0])
    best_hits = int(hs[hs.model == best].total_hits.iloc[0])
    top_hit = " and ".join(hs[hs.total_hits == hs.total_hits.max()].model)
    html(f'''<div class="card" style="background:#f9fafb"><h4 style="margin-top:0">How to Read the Charts</h4><ul>
      <li><strong>5-1 Error: </strong>Lower bars are better. WAPE is a relative error (%) that lets large and small districts be compared together; MAE is the average error in parcels per district-task pair.</li>
      <li><strong>5-2 Variable importance: </strong>A longer bar means the forecast gets much worse when that input is shuffled, so the model relies on it more.</li>
      <li><strong>5-3 Hits: </strong>Bars above the red dashed line (random pick, {rnd:.1f} hits) mean the model found growing districts better than chance.</li></ul>
      <h4>Summary of Results</h4><ul>
      <li><strong>Volume accuracy: </strong>The most accurate model is {best}. Its 2023 WAPE of {best_w:.2f}% is {ratio_txt} of the Baseline's {base_w:.2f}% (same month last year, used as-is). {fest_txt}</li>
      <li><strong>Extra inputs: </strong>{extra_txt} In {best}, past-volume inputs (previous month, 3-month average, same month last year) account for about {past_share:.0f}% of total importance.</li>
      <li><strong>Catching the top 5: </strong>All models catch {hs.mean_hits.min():.2f}–{hs.mean_hits.max():.2f} of the actual top 5 per month, about {hs.lift_vs_random.min():.1f}–{hs.lift_vs_random.max():.1f}× the random pick ({rnd:.1f}).
          However, over 12 months {best} caught {best_hits} versus {base_hits} for the Baseline (most hits: {top_hit}). Predicting how large volume will be is far easier than ranking where it will grow the most.</li>
      <li><strong>How to use it: </strong>Use {best} forecasts to size the workforce, and, given the limited hit rate, treat its monthly top 5 as a shortlist to check against field information (Step 6).</li></ul></div>''')
