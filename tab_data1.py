"""Data 1 tab: holiday- and seasonality-based forecast of Seoul parcel volume (Steps 0-6)."""
import streamlit as st

import data1_eda
import data1_step5
import data1_step6
from common import html
from data1_base import volume_data

STEPS = [("d1s0", "Mission"), ("d1s1", "Volume"), ("d1s2", "Hot spots"), ("d1s3", "Calendar"),
         ("d1s4", "Warehouse"), ("d1s5", "Forecast"), ("d1s6", "Decision")]


def render():
    d1 = volume_data()
    html(f'''<div class="hero"><div class="eb">DATA 1 · DEMAND FORECASTING</div>
      <h1>Holiday- and Seasonality-Based Forecast of Seoul Parcel Volume</h1>
      <p>Forecast next month's outbound and inbound volume, and check first the districts and jobs expected to rise the most above normal.</p>
      <h4 style="margin:18px 0 12px;color:#fff;font-size:18px">What is on your desk: past volume, the calendar, item mix, warehouse space</h4>
      <div class="kpis">
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Districts</div><div class="v">{d1.district.nunique()}</div></div>
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Period</div><div class="v">{d1.year.min()} to {d1.year.max()}</div></div>
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Items</div><div class="v">{d1['item'].nunique()}</div></div>
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Directions</div><div class="v">2</div></div></div>
      <div class="kpis" style="grid-template-columns:repeat(3,1fr);margin:0">
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Calendar</div><div style="font-size:15px;font-weight:700">설날/추석, holidays, number of weekdays</div></div>
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Warehouse</div><div style="font-size:15px;font-weight:700">Floor area (2021 value)</div></div>
        <div class="kpi" style="background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.12)"><div class="l" style="color:#9ca3af">Unit of analysis</div><div style="font-size:15px;font-weight:700">district × year-month × item × direction</div></div></div>
      </div>''')
    html('<div class="note" style="margin-bottom:10px"><b>Steps:</b> ' + " · ".join(
        f'<a href="#{a}" style="color:#374151">{i}. {n}</a>' for i, (a, n) in enumerate(STEPS)) + "</div>")
    data1_eda.step0()
    st.divider()
    data1_eda.step1()
    st.divider()
    data1_eda.step2()
    st.divider()
    data1_eda.step3()
    st.divider()
    data1_eda.step4()
    st.divider()
    data1_step5.render()
    st.divider()
    data1_step6.render()
