"""Data 1 tab, Steps 0-4 (mission and EDA), ported from R/tab_data1.R."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from common import html, insight, plot, step_header
from data1_base import (DIRS, MONTH_ABB, dist_en, holidays, md, num, short, volume_data, warehouse)

CODE = lambda s: f'<code>{s}</code>'


# ---------------------------------------------------------------- Step 0
def step0():
    step_header(0, "Mission", "Become the operations manager and forecast next month", anchor="d1s0")
    html('<div class="quote" style="font-weight:400">Congratulations! You have been hired as a Seoul parcel operations manager. '
         'Now you will forecast next month\'s outbound and inbound volume. You have staff for only 5 of the 50 district-job pairs, '
         'so you must choose where they go. Among Seoul\'s 25 districts, which district\'s direction will rise the most above normal?</div>'
         '<p class="note">(Note: In reality, staff would be moved from districts expected to decline to those expected to rise. '
         'To keep things simple, we assume extra staff are added only to districts expected to rise.)</p>')
    c = st.columns(3)
    for col, (t, b) in zip(c, [
        ("Where and what?", "Which district's direction will rise, and which items does that district mainly handle?"),
        ("Which information helps?", "How well can past volume and calendar information alone forecast next month? Does adding item mix and warehouse floor area help?"),
        ("Who to check first?", "If we check only 5 district × job (inbound, outbound) pairs each month, which model best finds the places that actually rose the most?")]):
        col.markdown(f'<div class="card"><div style="font-size:18px;font-weight:700;margin-bottom:6px">{t}</div>{b}</div>', unsafe_allow_html=True)
    html('<p class="note"><b>Outbound · pickup (collection) staff:</b> when outbound rises, the collection work of visiting sellers to pick up parcels gets heavier. '
         '<b>Inbound · sorting & delivery staff:</b> when inbound rises, sorting and last-mile delivery work gets heavier.</p>'
         '<p class="note">In one line: instead of adding staff everywhere, check first the places expected to rise.</p>')


# ---------------------------------------------------------------- Step 1
def _tot(d, dr):
    return d[d.direction == dr].groupby(["year", "ym"], as_index=False)["volume"].sum().sort_values("ym")


def _swing(d, dr):
    x = _tot(d, dr)["volume"].to_numpy()
    return np.mean(np.abs(np.diff(x) / x[:-1])) * 100 if len(x) > 1 else np.nan


def step1():
    d1 = volume_data()
    hol = holidays()
    step_header(1, "EDA 1", "Volume: How does Seoul's parcel volume move over time?", anchor="d1s1")
    html('<div class="guide"><b>Outbound</b> = parcels sent out of a district (sellers hand them over for pickup). '
         '<b>Inbound</b> = parcels arriving in a district (sorted and delivered to customers).</div>')
    dr = st.radio("Direction", DIRS, horizontal=True, key="d1_s1_dir")
    s = d1[d1.direction == dr].groupby(["year", "mon", "ym"], as_index=False)["volume"].sum()
    s["pre"] = s.ym.isin(hol.pre_ym)
    s["t"] = (s.year - d1.year.min()) * 12 + s.mon
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.t, y=s.volume, mode="lines", line=dict(color="#6b7280"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=s.t, y=s.volume, mode="markers", showlegend=False,
                             marker=dict(size=8, color=np.where(s.pre, "#f59e0b", "#9ca3af")),
                             customdata=np.stack([s.ym, np.where(s.pre, "(pre-holiday month)", ""), s.volume.map(num)], axis=1),
                             hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>Monthly volume <b>%{customdata[2]}</b><extra></extra>"))
    years = sorted(d1.year.unique())
    fig.update_layout(title="Seoul total monthly volume", yaxis_title="Monthly volume",
                      xaxis=dict(tickvals=[(i * 12) + 1 for i in range(len(years))], ticktext=[str(y) for y in years], showgrid=False))
    plot(fig, 340, key="d1_s1_plot")
    html('<p class="note">Orange dot = the month that the 14 days before 설날/추석 mostly fall in. Hover over a point.</p>')

    d = _tot(d1, dr)
    M = lambda x: f"{x / 1e6:.1f}M"
    yr = d.groupby("year", as_index=False)["volume"].mean()
    yhi, ylo = yr.loc[yr.volume.idxmax()], yr.loc[yr.volume.idxmin()]
    mhi, mlo = d.loc[d.volume.idxmax()], d.loc[d.volume.idxmin()]
    sw, sw_o, sw_i = _swing(d1, dr), _swing(d1, "Outbound"), _swing(d1, "Inbound")
    out_more = sw_o > sw_i
    see = [f"Monthly volume was highest in {int(yhi.year)} (average {M(yhi.volume)} per month) and lowest in {int(ylo.year)} ({M(ylo.volume)})."]
    if len(yr) >= 2:
        chg = (yr.volume.iloc[-1] / yr.volume.iloc[0] - 1) * 100
        see.append(f"From {int(yr.year.iloc[0])} to {int(yr.year.iloc[-1])}, the yearly average {'rose' if chg >= 0 else 'fell'} by {abs(chg):.1f}%.")
    see += [f"The busiest month was {mhi.ym} ({M(mhi.volume)}) and the quietest was {mlo.ym} ({M(mlo.volume)}).",
            f"Volume moves by about {sw:.1f}% from one month to the next. Outbound: {sw_o:.1f}%, Inbound: {sw_i:.1f}%."]
    learned = ["The volume level shifts from year to year, so next month is likely to look like recent months. Past volume is the most basic information for the forecast.",
               "Volume also swings from month to month, so one month alone can mislead. The recent average and the same month last year help."]
    if out_more:
        learned.append("Outbound swings more than inbound, so it may be harder to forecast.")
    learned.append(f"Link to Step 5: past volume became 3 variables: previous-month volume ({CODE('lag1')}), 3-month average ({CODE('roll3_mean')}) "
                   f"and same month last year ({CODE('lag12')}). They are inputs to every model, and {CODE('lag12')} alone is the Baseline.")
    nxt = (f"Is past volume alone enough to forecast next month? Is {'outbound' if out_more else 'inbound'}, which swings more, harder to forecast than "
           f"{'inbound' if out_more else 'outbound'}? (Checked in Step 5)")
    insight("Follow the line over time. See whether the level stays flat or shifts between years, how much it jumps from month to month, and compare outbound with inbound.",
            see, learned, nxt)


# ---------------------------------------------------------------- Step 2
def step2():
    d1 = volume_data()
    step_header(2, "EDA 2", "Hot spots: Does the item mix differ by district?", "Pick up the first item: parcel volume", anchor="d1s2")
    html('<div class="guide">Models in Step 5 predict the total of each district and direction. This heatmap shows what each district\'s volume is made of.</div>')
    years = sorted(d1.year.unique())
    c1, c2 = st.columns([1, 3])
    dr = c1.radio("Direction", DIRS, horizontal=True, key="d1_s2_dir")
    yr = c2.radio("Year", years, index=len(years) - 1, horizontal=True, key="d1_s2_year")
    html('<p class="note">Color = share (%) of the district\'s volume that the item makes up · Row order is fixed by the 2023 Seoul-average share</p>')

    def shares(dd):
        g = dd.groupby(["district", "item"], as_index=False)["volume"].sum()
        g["tot"] = g.groupby("district")["volume"].transform("sum")
        g["share"] = g.volume / g.tot
        return g
    g = shares(d1[(d1.direction == dr) & (d1.year == yr)])
    ordr = shares(d1[(d1.direction == dr) & (d1.year == max(years))]).groupby("item")["share"].mean().sort_values(ascending=False).index.tolist()
    ordr += [i for i in g.item.unique() if i not in ordr]
    dists = sorted(d1.district.unique())
    z = g.pivot(index="item", columns="district", values="share").reindex(index=ordr[::-1], columns=dists)
    v = g.pivot(index="item", columns="district", values="volume").reindex(index=ordr[::-1], columns=dists)
    t = g.pivot(index="item", columns="district", values="tot").reindex(index=ordr[::-1], columns=dists)
    xl = [dist_en(x) for x in dists]
    cd = np.dstack([np.vectorize(lambda a: num(a) if pd.notna(a) else "")(v.values),
                    np.vectorize(lambda a: num(a) if pd.notna(a) else "")(t.values),
                    np.tile(np.array(xl), (len(ordr), 1))])
    fig = go.Figure(go.Heatmap(z=z.values * 100, x=xl, y=z.index, colorscale=[[0, "#fff7ee"], [1, "#c2410c"]],
                               xgap=1, ygap=1, customdata=cd, colorbar=dict(title="Item share", ticksuffix="%"),
                               hovertemplate="<b>%{customdata[2]} · %{y}</b><br>Item volume %{customdata[0]}<br>District total volume %{customdata[1]}<br>Share <b>%{z:.1f}%</b><extra></extra>"))
    fig.update_layout(title=f"{yr} {dr}: item share by district", xaxis=dict(tickangle=-45))
    plot(fig, 540, key="d1_s2_plot")
    insight("Look for the dark cells. See whether the dark item differs by district or most districts look alike, and compare outbound with inbound.",
            ["<strong>Outbound: </strong>In most districts Apparel has the top share (18 of 25 districts in 2023; Seoul average about 26%). The second and lower items (Living & Health, Food, Other, etc.) differ slightly by district. Some districts lean heavily on one item (용산구 Digital & Appliances 52%, 송파구 Food).",
             "<strong>Inbound: </strong>In almost every district the order is Food → Apparel → Living & Health, and the differences between districts are small."],
            ["Inbound looks similar in every district, so item mix may tell little about one district from another.",
             "Outbound mix differs by district, and some districts lean on a single item. Even with the same total volume, the workload differs when the mix differs.",
             "However, this figure shows only the usual mix. It does not tell which item is growing.",
             f"Link to Step 5: the item mix became 11 item-share variables ({CODE('share_*')}), each item's share of the district's volume over the previous 12 months. Only past months are used, so no future information leaks in. These variables are inputs to M2-2 and M3.",
             "Link to Step 6: the same item shares appear in the placement table as 'Top items' (the top 3 items over the past 12 months, with a note when an item is at least 1.5× the Seoul average). They are a reference for planning staff, not a forecast."],
            "If we know the item mix, does the forecast of next month's total improve? In particular, for outbound where the mix differs by district, does M2-2 improve more over M1? (Checked in Step 5)")
    html('<p class="note" style="margin-top:6px">This shows the usual mix. It does not show which item grows.</p>')


# ---------------------------------------------------------------- Step 3
YEAR_PAL = ["#E16A86", "#B88A00", "#50A315", "#00AD9A", "#009ADE", "#C86DD7"]   # R hcl.colors(6, "Dark 3")


def step3():
    d1 = volume_data()
    hol = holidays()
    years = sorted(d1.year.unique())
    pal = dict(zip(years, YEAR_PAL))
    pre_lab = hol.groupby("pre_ym")["name"].apply(lambda x: "/".join(x)).to_dict()
    step_header(3, "EDA 3", "Calendar: Does the calendar decide when volume peaks?", "Pick up the second item: the calendar", anchor="d1s3")
    html('<p class="note">Compare the same month across years to see whether the calendar month alone shows a repeating pattern. Pick a year to highlight it and see the 14 days before 설날/추석 for that year.</p>')
    dists = sorted(d1.district.unique())
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 3, 1.4])
    dist = c1.selectbox("District", ["All Seoul"] + dists, key="d1_s3_dist")
    dr = c2.radio("Direction", DIRS, horizontal=True, key="d1_s3_dir")
    sel = c3.radio("Year", ["All years"] + [str(y) for y in years], index=len(years), horizontal=True, key="d1_s3_year")
    show = c4.checkbox("Show 14 days before holidays", True, key="d1_s3_show")
    d = d1[d1.direction == dr]
    if dist != "All Seoul":
        d = d[d.district == dist]
    s = d.groupby(["year", "mon"], as_index=False)["volume"].sum().sort_values(["year", "mon"])
    s["ym"] = s.apply(lambda r: f"{int(r.year)}-{int(r.mon):02d}", axis=1)
    s["chg"] = (s.volume / s.volume.shift(1) - 1) * 100

    def hover(sub):
        lab = sub.ym.map(lambda x: f" (14 days before {pre_lab[x]} mostly fall in this month)" if x in pre_lab else "")
        chg = sub.chg.map(lambda x: f"<br>vs. previous month <b>{x:+.1f}%</b>" if pd.notna(x) else "")
        return np.stack([sub.ym, lab, sub.volume.map(num), chg], axis=1)
    ht = "<b>%{customdata[0]}</b>%{customdata[1]}<br>Monthly volume <b>%{customdata[2]}</b>%{customdata[3]}<extra></extra>"
    fig = go.Figure()
    if sel == "All years":
        for y in years:
            sub = s[s.year == y]
            fig.add_trace(go.Scatter(x=sub.mon, y=sub.volume, mode="lines+markers", name=str(y), line=dict(color=pal[y], width=2),
                                     customdata=hover(sub), hovertemplate=ht))
    else:
        y0 = int(sel)
        if show:
            for _, h in hol[hol.year == y0].iterrows():
                fig.add_vrect(x0=h.xmin, x1=h.xmax, fillcolor="#f59e0b" if h["name"] == "설날" else "#10b981", opacity=0.18, line_width=0)
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, symbol="square",
                              color="#f59e0b" if h["name"] == "설날" else "#10b981", opacity=0.4), name=f"14 days before {h['name']}"))
        for y in years:
            if y == y0:
                continue
            sub = s[s.year == y]
            fig.add_trace(go.Scatter(x=sub.mon, y=sub.volume, mode="lines+markers", line=dict(color="#d1d5db", width=1.5),
                                     marker=dict(size=5), showlegend=False, customdata=hover(sub), hovertemplate=ht))
        sub = s[s.year == y0]
        fig.add_trace(go.Scatter(x=sub.mon, y=sub.volume, mode="lines+markers", line=dict(color=pal[y0], width=3),
                                 marker=dict(size=8), name=str(y0), customdata=hover(sub), hovertemplate=ht))
    fig.update_layout(title=f"{dist} · {dr} · {sel}", yaxis_title="Monthly volume",
                      xaxis=dict(tickvals=list(range(1, 13)), ticktext=MONTH_ABB, range=[0.5, 12.5], showgrid=False))
    plot(fig, 440, key="d1_s3_plot")
    html('<p class="note">Shading = 14 days before the holiday (orange: 설날, green: 추석). Hover over a point.</p>')
    if sel == "All years":
        html('<p class="note">Shading is hidden when all years are shown, because the 14-day windows of different years would overlap. Pick a year to see its windows.</p>')
    else:
        h = hol[hol.year == int(sel)].sort_values("date")
        html(f'<p class="note">{sel}: ' + " · ".join(
            f"{r['name']} {md(r.date)} (shaded {md(r.start)} – {md(r.date - pd.Timedelta(days=1))})" for _, r in h.iterrows()) + "</p>")

    # insight (all years, selected district)
    dd = d1 if dist == "All Seoul" else d1[d1.district == dist]
    mo = dd.groupby(["direction", "year", "mon"], as_index=False)["volume"].sum()
    pk = mo.sort_values("volume", ascending=False).groupby(["direction", "year"], as_index=False).first()
    po, pn = pk[pk.direction == "Outbound"].sort_values("year"), pk[pk.direction == "Inbound"].sort_values("year")
    both = po.merge(pn, on="year", suffixes=("_o", "_i"))
    n_same, n_both = int((both.mon_o == both.mon_i).sum()), len(both)
    n_pkm = pk.mon.nunique()
    txt = lambda p: ", ".join(f"{int(r.year)}-{int(r.mon):02d}" for _, r in p.iterrows())
    mo["r"] = mo.volume / mo.groupby(["direction", "year"])["volume"].transform("mean")
    si = mo.groupby(["direction", "mon"], as_index=False)["r"].mean()

    def si_txt(dr_):
        x = si[si.direction == dr_]
        lo, hi = x.loc[x.r.idxmin()], x.loc[x.r.idxmax()]
        return (f"{dr_}: lowest in {MONTH_ABB[int(lo.mon) - 1]} ({(lo.r - 1) * 100:+.0f}% vs the yearly average), "
                f"highest in {MONTH_ABB[int(hi.mon) - 1]} ({(hi.r - 1) * 100:+.0f}%).")
    fm = mo[mo.mon.isin([1, 2, 3])].pivot_table(index=["direction", "year"], columns="mon", values="volume", aggfunc="sum").dropna()
    fm = fm[(fm > 0).all(axis=1)]
    fmr = {dr_: dict(n=len(g), dip=int((g[2] < g[1]).sum()), up=int((g[3] > g[2]).sum()))
           for dr_, g in fm.groupby(level=0)}
    has_fm = "Outbound" in fmr and "Inbound" in fmr
    see = [f"<strong>Outbound peak month: </strong>{txt(po)}", f"<strong>Inbound peak month: </strong>{txt(pn)}"]
    if n_both:
        see.append(f"<strong>Outbound vs inbound peak: </strong>In {n_same} of {n_both} years, the peak month is the same for outbound and inbound.")
    see.append(f"<strong>Month pattern (vs each year's average): </strong><br>{si_txt('Outbound')}<br>{si_txt('Inbound')}")
    if has_fm:
        fo, fi = fmr["Outbound"], fmr["Inbound"]
        see.append(f"<strong>Jan → Feb → Mar: </strong><br>Outbound: Jan→Feb fell in {fo['dip']} of {fo['n']} years, Feb→Mar rose in {fo['up']} of {fo['n']}."
                   f"<br>Inbound: Jan→Feb fell in {fi['dip']} of {fi['n']} years, Feb→Mar rose in {fi['up']} of {fi['n']}.")
    learned = [f"The busiest month changes from year to year (spread over {n_pkm} different months), so the month alone ('which month is it?') cannot reliably time the surge."
               if n_pkm > 1 else "The busiest month is the same every year, so under this selection the month alone may explain the big picture."]
    if has_fm:
        tot = fo["n"] + fi["n"]
        dip, up = (fo["dip"] + fi["dip"]) / tot, (fo["up"] + fi["up"]) / tot
        learned.append("Volume tends to dip from January to February and recover in March in most years, so the calendar month carries some information about volume."
                       if dip >= 2 / 3 and up >= 2 / 3 else "The Jan–Feb–Mar pattern is not consistent across years, so the month pattern alone is not clear-cut.")
    if n_both:
        learned.append("Outbound and inbound peak in the same month in every year, so both directions get busy at the same time." if n_same == n_both
                       else "Outbound and inbound peaks are mostly at similar times but not always the same, so check each direction separately." if n_same * 3 >= n_both * 2
                       else "Outbound and inbound peak months often differ, so the two directions are hard to treat with the same monthly pattern.")
    learned += ["Based on the selected district and all years; results may change with other choices. The effect of calendar information is checked with the M1 error in Step 5.",
                f"Link to Step 5: the calendar became 3 variables for the forecast month: the number of weekdays ({CODE('n_weekdays')}), public holidays ({CODE('n_holidays')}), "
                f"and days within the 14 days before Seollal or Chuseok ({CODE('n_pre_festival_days')}). They are inputs to M1, and therefore also to M2-1, M2-2 and M3."]
    insight("Compare the same month across years. See which months are high or low, whether the pattern repeats every year, and whether outbound and inbound peak in the same month. Pick a year to see its 14-day holiday windows.",
            see, learned,
            "How much better is the model that adds calendar information (설날/추석, holidays, number of weekdays) to past volume (M1) than the same month last year (Baseline)? (Checked in Step 5)")


# ---------------------------------------------------------------- Step 4
def _s4(d1, wh, dr, yr):
    d = d1[(d1.direction == dr) & (d1.year == yr)].groupby(["district", "ym"], as_index=False)["volume"].sum()
    d = d.groupby("district", as_index=False)["volume"].mean().rename(columns={"volume": "avg"}).merge(wh, on="district")
    return d[(d.area > 0) & (d.avg > 0)]


def step4():
    d1, wh = volume_data(), warehouse()
    years = sorted(d1.year.unique())
    step_header(4, "EDA 4", "Warehouse: Do districts with bigger warehouses also handle more parcels?", "Pick up the third item: warehouse floor area", anchor="d1s4")
    html('<div class="guide">Each dot is a district. Do districts with larger warehouses also handle more parcels?</div>')
    c1, c2, c3 = st.columns([1, 3, 1.4])
    dr = c1.radio("Direction", DIRS, horizontal=True, key="d1_s4_dir")
    yr = c2.radio("Year", years, index=len(years) - 1, horizontal=True, key="d1_s4_year")
    lg = c3.checkbox("Show axes on a log scale", True, key="d1_s4_log")
    d = _s4(d1, wh, dr, yr)
    rho = stats.spearmanr(d.area, d.avg).statistic
    xs, ys = (np.log10(d.area), np.log10(d.avg)) if lg else (d.area, d.avg)
    fit = stats.linregress(xs, ys)
    pv = "< 0.001" if fit.pvalue < 0.001 else f"{fit.pvalue:.3f}"
    html(f'<div style="margin-bottom:6px"><span class="fact"><b>Rank correlation (Spearman): {rho:.2f}</b></span>'
         f'<span class="note">{len(d)} dots</span><div class="note" style="font-size:12px;margin-top:2px">'
         f'Trend line (linear fit{" on log–log axes" if lg else ""}): R² = {fit.rvalue ** 2:.2f} · p-value = {pv}</div></div>')
    xx = np.linspace(xs.min(), xs.max(), 50)
    yy = fit.intercept + fit.slope * xx
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=10 ** xx if lg else xx, y=10 ** yy if lg else yy, mode="lines", line=dict(color="#9ca3af", dash="dash"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d.area, y=d.avg, mode="markers+text", text=d.district, textposition="top center",
                             textfont=dict(size=10, color="#6b7280"), marker=dict(color="#c2410c", size=11, opacity=0.85), showlegend=False,
                             customdata=np.stack([d.district, d.area.map(num), d.avg.map(num)], axis=1),
                             hovertemplate="<b>%{customdata[0]}</b><br>Warehouse floor area %{customdata[1]}<br>Monthly mean volume %{customdata[2]}<extra></extra>"))
    fig.update_layout(title=f"{yr} {dr}: warehouse floor area vs monthly mean volume",
                      xaxis=dict(title="Warehouse floor area (2021)", type="log" if lg else "linear"),
                      yaxis=dict(title="Monthly mean volume", type="log" if lg else "linear"))
    plot(fig, 480, key="d1_s4_plot")
    html('<p class="note">x = warehouse floor area (2021 value, fixed when the year changes) · y = monthly mean volume of the selected year · dashed line = trend line</p>')

    def r_of(dr_):
        x = _s4(d1, wh, dr_, yr)
        return stats.spearmanr(x.area, x.avg).statistic if len(x) >= 3 else np.nan
    r_o, r_i = r_of("Outbound"), r_of("Inbound")
    has_both = np.isfinite(r_o) and np.isfinite(r_i)
    res = ys - (fit.intercept + fit.slope * xs)
    hi, lo = d.district.iloc[int(np.argmax(res))], d.district.iloc[int(np.argmin(res))]
    see = [f"<strong>{yr} {dr}: </strong>rank correlation {rho:.2f} ({len(d)} dots)."]
    if has_both:
        see.append(f"<strong>Outbound vs inbound: </strong>outbound {r_o:.2f}, inbound {r_i:.2f}.")
    see.append(f"<strong>Districts far from the trend line: </strong>{hi} (more volume than its warehouse size suggests), {lo} (less volume than its warehouse size suggests).")
    l1 = ("Districts with bigger warehouses clearly tend to have more volume. Warehouse floor area can be read as information about a district's basic size." if rho >= 0.6
          else "Districts with bigger warehouses tend to have more volume, but the pattern is not clear-cut. Floor area seems to tell only part of a district's basic size." if rho >= 0.3
          else "The link between warehouse size and volume is weak, so warehouse size alone can hardly explain volume." if rho > -0.3
          else "Districts with bigger warehouses tend to have less volume, so warehouse size alone cannot explain volume.")
    learned = [l1]
    if has_both:
        learned.append("The strength of the link is similar for outbound and inbound." if abs(r_o - r_i) < 0.2
                       else f"The strength of the link differs between outbound and inbound (stronger for {'outbound' if r_o > r_i else 'inbound'}).")
    learned += ["Districts far from the trend line may be driven by reasons other than warehouse size (item mix, population, etc.).",
                f"Link to Step 5: each district's 2021 warehouse floor area ({CODE('warehouse_area_m2')}) is used as a fixed district attribute in M2-1 and M3."]
    insight("See whether the dots rise toward the upper right. Find the districts far from the line, and compare outbound and inbound and different years.",
            see, learned,
            "If we add warehouse floor area, does the forecast get better than using past volume alone? If past volume already contains a district's size, M2-1 may not improve over M1. (Checked in Step 5 with M2-1)")
    html('<p class="note" style="margin-top:6px">This shows a link, not a cause.</p>')
