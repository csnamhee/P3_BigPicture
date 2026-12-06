"""Data 1 tab, Step 6 Decision, ported from R/step6_decision.R.

Turns Step 5's forecasts into a month-end staffing decision: placement table -> decision sentence
-> 12-month check -> insight. Uses only the pre-computed forecast results and the volume data.
"""
from __future__ import annotations

import calendar
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import html, plot, step_header
from data1_base import (DISTRICT_EN, ITEM_KO, MODEL_COLORS, MODELS, MONTH_ABB, TASK_EN, forecast, num, volume_data)

LIVE = "2024-01"
HOLIDAY_YM = ["2019-02", "2019-09", "2020-01", "2020-10", "2021-02", "2021-09", "2022-02", "2022-09", "2023-01", "2023-09"]
ACTION = {"Outbound": {"deploy": "Send now; re-check pickup routes", "reserve": "Hold; release if seller orders confirm the rise"},
          "Inbound": {"deploy": "Send now; extend the sorting shift", "reserve": "Hold; release if hub arrivals confirm the rise"}}
ITEM_TIP = {"food": "consider fresh / cold handling space", "digital": "consider vans for large, fragile parcels",
            "furniture": "consider vans for large parcels", "fashion_clothing": "consider capacity for return pickups",
            "fashion_acc": "expect many small parcels (longer sorting)", "beauty": "expect many small parcels (longer sorting)"}
MONTHS23 = [f"2023-{i:02d}" for i in range(1, 13)]

CSS = """<style>
.s6-t{width:100%;border-collapse:collapse;font-size:13px;background:#fff}
.s6-t th{font-size:11px;letter-spacing:.06em;color:#6b7280;text-align:left;border-bottom:2px solid #e5e7eb;padding:8px 6px;white-space:nowrap}
.s6-t td{border-bottom:1px solid #f1f5f9;padding:8px 6px;vertical-align:top}
.s6-t td.num{text-align:right;white-space:nowrap}
.s6-rank{display:inline-block;width:24px;height:24px;line-height:24px;text-align:center;border-radius:50%;background:#111827;color:#fff;font-weight:700;font-size:12px}
.s6-task{display:inline-block;border-radius:6px;padding:1px 8px;font-size:12px;font-weight:600;white-space:nowrap}
.s6-Outbound{background:#fff7ed;color:#c2410c}.s6-Inbound{background:#eff6ff;color:#1d4ed8}
.s6-status{display:inline-block;border-radius:6px;padding:1px 7px;font-size:11px;font-weight:700;margin-bottom:3px}
.s6-deploy{background:#dcfce7;color:#166534}.s6-reserve{background:#f3f4f6;color:#4b5563}
.s6-share{font-size:16px;font-weight:700}.s6-sub{color:#6b7280;font-size:12px}
.s6-hit{color:#15803d;font-weight:700}.s6-miss{color:#9ca3af}
.s6-kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}
.s6-kpi div{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:10px 12px}
.s6-kpi b{display:block;font-size:22px;color:#111827}.s6-kpi span{font-size:12px;color:#6b7280}
</style>"""


def mlabel(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{calendar.month_abbr[m]} {y}"


def pct(x, d=0):
    return f"{x:.{d}f}%" if x is not None and np.isfinite(x) else "–"


def prev_months(ym, n):
    y, m = int(ym[:4]), int(ym[5:7])
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y}-{m:02d}")
    return out


@st.cache_resource(show_spinner=False)
def prepare():
    res = forecast()
    p23 = res["predictions_2023"]
    pred23 = pd.DataFrame({"ym": p23["연월"], "district": p23["자치구"], "direction": p23.direction, "model": p23.model,
                           "pred": p23.pred, "recent3": p23.roll3_mean, "expected_add": p23.expected_add,
                           "actual": p23.actual, "actual_add": p23.actual_add, "festival": p23.is_festival_month.astype(bool)})
    act = pred23[["ym", "district", "direction", "actual_add"]].drop_duplicates()
    act = act.sort_values(["ym", "actual_add", "district", "direction"], ascending=[True, False, True, True])
    act["actual_rank"] = act.groupby("ym").cumcount() + 1
    act["key"] = act.district + " " + act.direction

    t5 = res["top5_monthly"]
    picks = pd.DataFrame({"ym": t5.ym, "model": t5.model, "rank": t5["rank"], "district": t5["자치구"], "direction": t5.direction,
                          "expected_add": t5.expected_add, "pred": t5.pred, "recent3": t5.recent3_mean})
    nm = res["next_month_forecast"]
    nm = nm[(nm["rank"] <= 5) & (nm.expected_add > 0)]
    picks = pd.concat([picks, pd.DataFrame({"ym": nm["연월"], "model": nm.model, "rank": nm["rank"], "district": nm["자치구"],
                                            "direction": nm.direction, "expected_add": nm.expected_add, "pred": nm.pred,
                                            "recent3": nm.recent3_mean})], ignore_index=True)
    picks["key"] = picks.district + " " + picks.direction
    picks = picks.merge(act[["ym", "key", "actual_add", "actual_rank"]], on=["ym", "key"], how="left")
    picks["district_en"] = picks.district.map(DISTRICT_EN)
    picks["pct"] = picks.expected_add / picks.recent3 * 100

    # deploy threshold: the model's WAPE for that task over the 12 months BEFORE the decision month
    p22 = res["predictions_2022"]
    fc = pd.concat([pd.DataFrame({"ym": p22["연월"], "direction": p22.direction, "model": p22.model, "a": p22.actual, "f": p22.pred}),
                    pd.DataFrame({"ym": pred23.ym, "direction": pred23.direction, "model": pred23.model, "a": pred23.actual, "f": pred23.pred})])
    rows = []
    for (m, ym) in picks[["model", "ym"]].drop_duplicates().itertuples(index=False):
        w = fc[(fc.model == m) & fc.ym.isin(prev_months(ym, 12))]
        for dr in ["Outbound", "Inbound"]:
            x = w[w.direction == dr]
            rows.append((m, ym, dr, (x.a - x.f).abs().sum() / x.a.sum() * 100))
    thr = pd.DataFrame(rows, columns=["model", "ym", "direction", "wape"])
    picks = picks.merge(thr.rename(columns={"wape": "thr"}), on=["model", "ym", "direction"], how="left")
    picks["deploy"] = picks.pct > picks.thr
    picks["share"] = picks.expected_add / picks.groupby(["ym", "model"])["expected_add"].transform("sum") * 100
    picks = picks.sort_values(["ym", "model", "rank"]).reset_index(drop=True)

    # model chosen in Step 5: most hits, ties -> lower WAPE
    hs = res["hit_summary"].copy()
    es = res["error_summary"][res["error_summary"].period == "Overall"].set_index("model")
    hs["wape"] = hs.model.map(es.WAPE)
    hs["o"] = hs.model.map(MODELS.index)
    hs = hs.sort_values(["total_hits", "wape", "o"], ascending=[False, True, True]).reset_index(drop=True)

    # month-level scoring
    sc = []
    for m in MODELS:
        for ym in MONTHS23:
            p = picks[(picks.ym == ym) & (picks.model == m)]
            a = act[act.ym == ym]
            best5 = a[a.actual_rank <= 5].actual_add.clip(lower=0).sum()
            got = p.actual_add.clip(lower=0).sum()
            rnd = 5 / len(a) * a.actual_add.clip(lower=0).sum()
            sc.append(dict(ym=ym, model=m, hits=int((p.actual_rank <= 5).sum()), n_picks=len(p), got=got, best5=best5, rnd=rnd,
                           cover=got / best5 * 100 if best5 > 0 else np.nan, cover_rnd=rnd / best5 * 100 if best5 > 0 else np.nan))
    score = pd.DataFrame(sc)
    fest = sorted(pred23[pred23.festival].ym.unique())
    return dict(res=res, pred23=pred23, act=act, picks=picks, thr=thr, hs=hs, score=score, fest=fest)


def item_mix(ym, keys):
    vd = volume_data()
    w = vd[vd.ym.isin(prev_months(ym, 12))]
    if w.empty:
        return {}
    seoul = w.pivot_table(index="direction", columns="item", values="volume", aggfunc="sum")
    seoul = seoul.div(seoul.sum(axis=1), axis=0)
    w = w.assign(key=w.district + " " + w.direction)
    out = {}
    for k in keys:
        x = w[w.key == k]
        if x.empty:
            out[k] = None
            continue
        s = x.groupby("item")["volume"].sum().sort_values(ascending=False)
        s = s / s.sum()
        ratio = s / seoul.loc[x.direction.iloc[0], s.index]
        cand = ratio.where(s >= 0.05, 0)
        dist = cand.idxmax()
        out[k] = dict(top=s.head(3), dist=dist if ratio[dist] >= 1.5 else None, dist_ratio=float(ratio[dist]))
    return out


def item_code(en_name):
    res = forecast()
    im = res["meta"]["item_map"]
    ko = ITEM_KO.get(en_name, en_name)
    r = im[im["품목"] == ko]
    return r.code.iloc[0] if len(r) else None


def render():
    P = prepare()
    res, act, picks_all, thr, hs, score, fest = P["res"], P["act"], P["picks"], P["thr"], P["hs"], P["score"], P["fest"]
    html(CSS)
    step_header(6, "Decision", "Decision: Pick the 5 spots and place your temporary staff",
                "Month-end desk: pick the 5 spots and place your temporary staff.", anchor="d1s6")
    best = hs.model.iloc[0]
    tie = hs[hs.total_hits == hs.total_hits.iloc[0]].model.tolist()
    tie_txt = ""
    if len(tie) > 1:
        other = [t for t in tie if t != best][0]
        tie_txt = (f" It tied with {', '.join(t for t in tie if t != best)}, and we keep {best} because its forecasts are more accurate "
                   f"(WAPE {hs.wape.iloc[0]:.2f}% vs {hs[hs.model == other].wape.iloc[0]:.2f}%): this step uses the forecast increases to split staff and to decide what goes out at once.")
    html(f'<div class="guide" style="margin-top:8px"><b>We use {best}. </b>In Step 5 it caught the most of the actual top 5 '
         f'({int(hs.total_hits.iloc[0])} of 60 over 2023). Picking places is what this step does, so we choose by hits.{tie_txt} You can switch models to compare.</div>')

    # ---------------- 6-1 placement table
    with st.container(border=True):
        html('<div class="eb" style="margin-bottom:6px">6-1 · MONTHLY PLACEMENT TABLE</div>')
        months = MONTHS23 + [LIVE]
        c1, c2, c3 = st.columns([1.4, 1.1, 2], vertical_alignment="bottom")
        month = c1.selectbox("Forecast month", months, format_func=lambda x: mlabel(x) + (" · next month (live)" if x == LIVE else ""), key="s6_month")
        model = c2.selectbox("Model", MODELS, index=MODELS.index(best), format_func=lambda x: f"{x} (Step 5 pick)" if x == best else x, key="s6_model")
        live = month == LIVE
        reveal = c3.checkbox("Reveal what actually happened", False, key="s6_reveal", disabled=live)
        show_actual = reveal and not live
        html('<div class="guide">You decide at the end of the previous month. Expected increase = forecast − average of the last 3 months. '
             'Top items = each item\'s share of that district-task volume over the 12 months before the forecast month (from the Step 2 data, not predicted by the model).</div>')
        p = picks_all[(picks_all.ym == month) & (picks_all.model == model)].reset_index(drop=True)
        mix = item_mix(month, p.key.tolist())
        thr_of = lambda dr: float(thr[(thr.model == model) & (thr.ym == month) & (thr.direction == dr)].wape.iloc[0])
        if p.empty:
            st.info("This model expects no district-task to rise above its recent average this month: no extra staff needed.")
        else:
            heads = ["RANK", "DISTRICT", "TASK", "EXPECTED INCREASE", "STAFF SHARE", "TOP ITEMS (PAST 12 MONTHS)", "RECOMMENDED ACTION"] + (["WHAT HAPPENED"] if show_actual else [])
            rows = []
            for _, r in p.iterrows():
                mx = mix.get(r.key)
                if mx is None:
                    items = '<span class="s6-sub">item data not found</span>'
                else:
                    items = " · ".join(f"{k} {pct(v * 100)}" for k, v in mx["top"].items())
                    if mx["dist"]:
                        t = ITEM_TIP.get(item_code(mx["dist"]))
                        items += f'<div class="s6-sub">{mx["dist"]} {mx["dist_ratio"]:.1f}× Seoul avg{" → " + t if t else ""}</div>'
                st_ = "deploy" if r.deploy else "reserve"
                cond = (f"+{r.pct:.1f}% &gt; model error {r.thr:.1f}%" if st_ == "deploy" else f"+{r.pct:.1f}% ≤ model error {r.thr:.1f}%")
                actual = ""
                if show_actual:
                    hit = (f'<div class="s6-hit">✓ actual top 5 (#{int(r.actual_rank)})</div>' if r.actual_rank <= 5
                           else f'<div class="s6-miss">✗ actual #{int(r.actual_rank)} of 50</div>')
                    actual = f'<td class="num"><div>{"+" if r.actual_add >= 0 else "−"}{num(abs(r.actual_add))}</div>{hit}</td>'
                rows.append(f'''<tr><td><span class="s6-rank">{int(r["rank"])}</span></td>
                  <td><b>{r.district_en}</b><div class="s6-sub">{r.district}</div></td>
                  <td><span class="s6-task s6-{r.direction}">{TASK_EN[r.direction]}</span><div class="s6-sub">{r.direction}</div></td>
                  <td class="num"><b>+{num(r.expected_add)}</b><div class="s6-sub">+{r.pct:.1f}% vs 3-mo avg</div></td>
                  <td class="num"><span class="s6-share">{pct(r.share)}</span><div class="s6-sub">of temp. staff</div></td>
                  <td>{items}</td>
                  <td><span class="s6-status s6-{st_}">{"DEPLOY NOW" if st_ == "deploy" else "RESERVE"}</span>
                      <div>{ACTION[r.direction][st_]}</div><div class="s6-sub">{cond}</div></td>{actual}</tr>''')
            html('<div style="overflow-x:auto"><table class="s6-t"><thead><tr>' + "".join(f"<th>{h}</th>" for h in heads)
                 + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
        notes = []
        if 0 < len(p) < 5:
            notes.append(f'<p class="note" style="color:#b35c00">Only {len(p)} district-task pair{" is" if len(p) == 1 else "s are"} expected to rise, so only {len(p)} spot{" is" if len(p) == 1 else "s are"} selected.</p>')
        if len(p):
            notes.append(f'<p class="note" style="font-weight:600;color:#111827">This month: {pct(p[p.deploy].share.sum())} of temporary staff deployed now, {pct(p[~p.deploy].share.sum())} held in reserve.</p>')
        notes.append(f'<p class="note">Rule: deploy now when the expected rise is larger than {model}\'s error for that task over the 12 months before {mlabel(month)} '
                     f'(WAPE: pickup {thr_of("Outbound"):.1f}%, sorting & delivery {thr_of("Inbound"):.1f}%). Only errors known at decision time are used, so the bar moves month to month: '
                     'lower when the model has been accurate lately, higher when it has not. A smaller rise cannot be told apart from forecast error, so its share waits in reserve and is released on field data. '
                     'Staff share = the spot\'s expected increase ÷ the total for the selected spots. Item notes appear only when an item\'s share is at least 1.5× the Seoul average.</p>')
        if live:
            notes.append('<p class="note">Jan 2024 is the real next month: its actual volume is not in our data, so there is nothing to reveal yet.</p>')
        html("".join(notes))

    # ---------------- 6-2 decision sentence
    html('<div class="eb" style="margin:6px 0">6-2 · DECISION</div>')
    year_cover = lambda m: score[score.model == m].got.sum() / score[score.model == m].best5.sum() * 100
    prev = prev_months(month, 1)[0]
    prev_lab = f"{calendar.month_name[int(prev[5:7])]} {prev[:4]}"
    if p.empty:
        html(f'<div class="quote" style="font-weight:400">End of {prev_lab}: {model} expects no district-task to rise above normal in {mlabel(month)}, so the manager keeps the usual staffing.</div>')
    else:
        D, R = p[p.deploy], p[~p.deploy]
        lst = lambda x: ", ".join(f"{r.district_en} ({TASK_EN[r.direction]}) {pct(r.share)}" for _, r in x.iterrows())
        main = f"End of {prev_lab}: the operations manager selects {len(p)} spot{'' if len(p) == 1 else 's'} for {mlabel(month)} and splits temporary staff by expected increase."
        dep = (f" Deploy now: {lst(D)} of temporary staff, because its expected rise is larger than the model's recent error." if len(D) == 1
               else f" Deploy now: {lst(D)}, together {pct(D.share.sum())} of temporary staff, because their expected rise is larger than the model's recent error." if len(D) > 1
               else " No spot rises clearly above the model's error, so no staff go out yet.")
        rest = (f" Hold in reserve: {lst(R)}, released when field data confirm the rise." if len(R) == 1
                else f" Hold in reserve: {lst(R)}, together {pct(R.share.sum())}, released when field data confirm the rise." if len(R) > 1 else "")
        if live:
            tail = f" Based on 2023, spots selected this way covered about {pct(year_cover(model))} of the surge that the best possible 5 spots could cover."
        elif show_actual:
            s = score[(score.ym == month) & (score.model == model)].iloc[0]
            tail = (" In fact, no district-task rose above its 3-month average this month, so there was no surge to cover." if np.isnan(s.cover)
                    else f" Result: {s.hits} of the {len(p)} selected spots were in the actual top 5 (deployed now: {int((D.actual_rank <= 5).sum())} of {len(D)}, "
                         f"reserve: {int((R.actual_rank <= 5).sum())} of {len(R)}). The selected spots covered {pct(s.cover)} of the surge that the best possible 5 spots could cover (random: {pct(s.cover_rnd)}).")
        else:
            tail = " Tick 'Reveal what actually happened' to check this plan."
        html(f'<div class="quote">{main}{dep}{rest}<span style="font-weight:400">{tail}</span></div>')

    # ---------------- 6-3 twelve-month check
    with st.container(border=True):
        html('<div class="eb" style="margin-bottom:6px">6-3 · WOULD THIS PLAN HAVE WORKED IN 2023?</div>'
             '<p class="note" style="margin:0">Surge covered = actual increase in our selected spots ÷ actual increase in the true top 5 (the best any 5 spots could do). '
             'It scores the selection (deployed and reserve spots together). Only positive increases count. Random = average of picking 5 of 50 pairs blindly.</p>')
        s = score[score.model == model]
        b = score[score.model == best]
        rnd_year = b.rnd.sum() / b.best5.sum() * 100
        pm = picks_all[(picks_all.model == model) & picks_all.ym.isin(MONTHS23)]
        dh, dn = int((pm.deploy & (pm.actual_rank <= 5)).sum()), int(pm.deploy.sum())
        rh, rn = int((~pm.deploy & (pm.actual_rank <= 5)).sum()), int((~pm.deploy).sum())
        tail = (" A small % rise in a large district can still be a large rise in parcels, so keeping a reserve for those spots matters."
                if (rh / rn if rn else 0) >= (dh / dn if dn else 0)
                else f" Deployed spots hit more often, as intended, but reserve spots still held {rh} of the {rh + dh} hits, so the reserve share matters.")
        extra = (f'<div style="grid-column:1/-1;background:none;border:none;padding:0"><span>Spots are selected only where a rise is expected ({int(s.n_picks.sum())} of 60 slots used). '
                 'Step 5 counts a full top 5 every month, so its count can differ slightly.</span></div>') if s.n_picks.sum() < 60 else ""
        html(f'''<div class="s6-kpi">
          <div><b>{pct(year_cover(model))}</b><span>{model}: surge covered over 2023</span></div>
          <div><b>{pct(year_cover("Baseline"))}</b><span>Baseline (same month last year)</span></div>
          <div><b>{pct(rnd_year)}</b><span>Random 5 picks</span></div>
          <div><b>{int(s.hits.sum())} / {int(s.n_picks.sum())}</b><span>{model}: selected spots in the actual top 5</span></div>
          <div style="grid-column:1/-1;background:none;border:none;padding:0"><span>Deployed-now spots: {dh} of {dn} were in the actual top 5. Reserve spots: {rh} of {rn}.{tail}</span></div>{extra}</div>''')
        series = [(model, f"{model} (selected)", MODEL_COLORS[model])] if model != "Baseline" else []
        series += [("Baseline", "Baseline", "#9ca3af")]
        fig = go.Figure()
        for fm in fest:
            i = int(fm[5:7]) - 1
            fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor="#f59e0b", opacity=0.10, line_width=0)
        for mm, name, col in series:
            x = score[score.model == mm].set_index("ym").reindex(MONTHS23)
            fig.add_trace(go.Bar(x=MONTH_ABB, y=x.cover, name=name, marker_color=col, hovertemplate="%{x} 2023 · " + name + "<br>Surge covered %{y:.0f}%<extra></extra>"))
        x = s.set_index("ym").reindex(MONTHS23)
        fig.add_trace(go.Bar(x=MONTH_ABB, y=x.cover_rnd, name="Random", marker_color="#d62728", hovertemplate="%{x} 2023 · Random<br>Surge covered %{y:.0f}%<extra></extra>"))
        for i, ym in enumerate(MONTHS23):
            if np.isnan(x.loc[ym, "cover"]):
                fig.add_annotation(x=MONTH_ABB[i], y=6, text="no rise", showarrow=False, font=dict(color="#9ca3af"))
        fig.update_layout(barmode="group",
                          xaxis=dict(title="Month (2023) · orange band = holiday month (Seollal / Chuseok day)", type="category", categoryarray=MONTH_ABB),
                          yaxis=dict(title="Surge covered", ticksuffix="%", range=[0, 105], tickvals=[0, 25, 50, 75, 100]),
                          legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
        html('<div style="font-weight:700;font-size:16px;margin-top:4px">How much of the possible surge did each plan cover?</div>')
        plot(fig, 360, key="s6_year_plot")
        html('<p class="note">Grey \'no rise\' = no district-task rose above its 3-month average that month, so there was no surge to cover.</p>')

    # ---------------- 6-4 insight
    m = model
    p = picks_all[(picks_all.model == m) & picks_all.ym.isin(MONTHS23)].copy()
    p["pair"] = p.district_en + " (" + p.direction.map(TASK_EN) + ")"
    freq = p.pair.value_counts()
    at = act[act.actual_rank <= 5]
    afreq = (at.district.map(DISTRICT_EN) + " (" + at.direction.map(TASK_EN) + ")").value_counts()
    top_pair = freq.index[0]
    tp = p[p.pair == top_pair].iloc[0]
    mx = item_mix(LIVE, [tp.key]).get(tp.key)
    mix_txt = "" if mx is None else " Over 2023 its volume was led by " + " and ".join(
        f"{k} ({pct(v * 100)})" for k, v in list(mx["top"].items())[:2]) + "."
    prec = p.groupby("direction").apply(lambda g: (g.actual_rank <= 5).mean() * 100, include_groups=False)
    npk = p.direction.value_counts()
    better = prec.idxmax()
    s = score[score.model == m]
    fs, ns = s[s.ym.isin(fest)], s[~s.ym.isin(fest)]
    fc_, nc_ = fs.got.sum() / fs.best5.sum() * 100, ns.got.sum() / ns.best5.sum() * 100
    vd = volume_data()
    tot = vd.pivot_table(index="ym", columns="direction", values="volume", aggfunc="sum").sort_index()
    prev3 = tot.shift(1).rolling(3).mean()
    r3 = (tot / prev3 - 1) * 100
    r3 = r3[r3.index >= "2019-01"]
    is_h = r3.index.isin(HOLIDAY_YM)
    hdrop, hother = r3[is_h].mean(), r3[~is_h].mean()
    fest_txt = "; ".join(f"{MONTH_ABB[int(r.ym[5:7]) - 1]} 2023: {num(r.best5)} parcels" for _, r in fs.iterrows())
    dep_avg = p.assign(x=p.share * p.deploy).groupby("ym").x.sum().mean()
    rnd_year = score[score.model == best].rnd.sum() / score[score.model == best].best5.sum() * 100
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    html(f'''<div class="ins"><div class="eb" style="margin-bottom:8px">RESULT SUMMARY · ANSWER TO THE MISSION</div><div class="ins-grid">
      <div class="cell"><b>Where (answer to Step 0)</b>{li([
        f"{m} selected {top_pair} most often ({int(freq.iloc[0])} of 12 months).{mix_txt}",
        f"In reality, {afreq.index[0]} was in the top 5 most often ({int(afreq.iloc[0])} of 12 months).",
        "The leading items are a hint about what drives the rise (hypothesis from Step 2), not a model result."])}</div>
      <div class="cell"><b>How much it helps</b>{li([
        f"Selecting only 5 of 50 district-tasks (10%), {m} covered {pct(year_cover(m))} of the surge that the best possible 5 spots could cover. Baseline covered {pct(year_cover('Baseline'))}, random about {pct(rnd_year)}.",
        f"It caught {int(s.hits.sum())} of 60 actual top-5 spots, about {s.hits.sum() / (12 * res['random_hit_expected']):.1f}× random."])}</div>
      <div class="cell"><b>When and in which task</b>{li([
        f"Holiday months: {pct(fc_)} covered vs {pct(nc_)} in other months. " + ("Holiday surges are harder to place: check those months with field information too." if fc_ < nc_ else "The plan held up in holiday months."),
        f"Why (link to Step 1): Seoul parcel volume falls in the Seollal / Chuseok month. In 2019-2023 it was {hdrop['Outbound']:+.1f}% (pickup) and {hdrop['Inbound']:+.1f}% (sorting & delivery) against the previous 3-month average, "
        f"while other months averaged {hother['Outbound']:+.1f}% and {hother['Inbound']:+.1f}%. So few spots rise at all and the surge to cover is small ({fest_txt}), and missing one spot drops coverage to 0%.",
        f"Of {int(npk.get('Outbound', 0))} selected pickup spots, {pct(prec.get('Outbound', np.nan))} were in the actual top 5; of {int(npk.get('Inbound', 0))} selected sorting & delivery spots, {pct(prec.get('Inbound', np.nan))}. Selection was more accurate for {TASK_EN[better].lower()} staff."])}</div>
      <div class="cell"><b>What it means for the business (hypotheses)</b>{li([
        f"<strong>Company: </strong>instead of adding staff to all 50 district-tasks, the plan selects 5 spots and splits temporary staff by expected increase. In 2023 about {pct(dep_avg)} of the staff went out at once on average; the rest waited in reserve for field data, so no one is sent on a rise the model cannot tell from its own error.",
        "<strong>Sellers (pickup): </strong>when outbound rises and pickup staff are already there, parcels leave on the promised day, which protects small online sellers' ratings.",
        "<strong>Customers (sorting & delivery): </strong>when inbound rises, extra sorting and delivery staff help keep delivery days from slipping, especially before holidays."])}</div>
      </div></div>
      <p class="note" style="margin-top:6px">Limits: 2023 is a back-test on one year (12 decisions). Staff cost and parcels per worker are not in the data, so benefits are described, not priced. Top items show the usual mix, not which item drove the increase.</p>''')
