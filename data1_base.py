"""Data 1 tab: shared data and labels (same rules as R/tab_data1.R and R/step5_forecast.R)."""
from __future__ import annotations

import calendar
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from common import DATA, load_rds

ITEM_EN = {"패션의류": "Apparel", "생활/건강": "Living & Health", "식품": "Food", "기타": "Other",
           "패션잡화": "Fashion Accessories", "디지털/가전": "Digital & Appliances", "화장품/미용": "Beauty",
           "도서/음반": "Books & Music", "스포츠/레저": "Sports & Leisure", "가구/인테리어": "Furniture & Interior",
           "출산/육아": "Baby & Kids"}
ITEM_KO = {v: k for k, v in ITEM_EN.items()}

DISTRICT_EN = {
    "강남구": "Gangnam-gu", "강동구": "Gangdong-gu", "강북구": "Gangbuk-gu", "강서구": "Gangseo-gu",
    "관악구": "Gwanak-gu", "광진구": "Gwangjin-gu", "구로구": "Guro-gu", "금천구": "Geumcheon-gu",
    "노원구": "Nowon-gu", "도봉구": "Dobong-gu", "동대문구": "Dongdaemun-gu", "동작구": "Dongjak-gu",
    "마포구": "Mapo-gu", "서대문구": "Seodaemun-gu", "서초구": "Seocho-gu", "성동구": "Seongdong-gu",
    "성북구": "Seongbuk-gu", "송파구": "Songpa-gu", "양천구": "Yangcheon-gu", "영등포구": "Yeongdeungpo-gu",
    "용산구": "Yongsan-gu", "은평구": "Eunpyeong-gu", "종로구": "Jongno-gu", "중구": "Jung-gu",
    "중랑구": "Jungnang-gu"}
PERIOD_EN = {"전체": "Overall", "명절 달": "Holiday months", "비명절 달": "Non-holiday months"}
TASK_EN = {"Outbound": "Pickup", "Inbound": "Sorting & Delivery"}
GROUP_EN = {"과거 물량": "Past volume", "달력": "Calendar", "창고 연면적": "Warehouse area",
            "과거 품목 구성비": "Past item mix"}
VAR_EN = {
    "lag1": "Previous-month volume", "roll3_mean": "3-month average volume", "lag12": "Same month last year",
    "n_weekdays": "Weekdays in month", "n_holidays": "Public holidays in month",
    "n_pre_festival_days": "Pre-Seollal/Chuseok days (14-day window)", "warehouse_area_m2": "Warehouse floor area",
    "share_furniture": "Item mix: Furniture & Interior", "share_etc": "Item mix: Other",
    "share_book_music": "Item mix: Books & Music", "share_digital": "Item mix: Digital & Appliances",
    "share_living_health": "Item mix: Living & Health", "share_sports": "Item mix: Sports & Leisure",
    "share_food": "Item mix: Food", "share_baby": "Item mix: Baby & Kids",
    "share_fashion_clothing": "Item mix: Apparel", "share_fashion_acc": "Item mix: Fashion Accessories",
    "share_beauty": "Item mix: Beauty"}

MODELS = ["Baseline", "M1", "M2-1", "M2-2", "M3"]
PERIODS = ["Overall", "Holiday months", "Non-holiday months"]
MODEL_COLORS = {"Baseline": "#9E9E9E", "M1": "#1F77B4", "M2-1": "#17BECF", "M2-2": "#FF7F0E", "M3": "#9467BD"}
PERIOD_COLORS = dict(zip(PERIODS, ["#4C72B0", "#DD8452", "#55A868"]))
GROUP_COLORS = {"Past volume": "#1F77B4", "Calendar": "#2CA02C", "Warehouse area": "#8C564B", "Past item mix": "#FF7F0E"}
DIRS = ["Outbound", "Inbound"]
MONTH_ABB = [calendar.month_abbr[i] for i in range(1, 13)]


def dist_en(x):
    return DISTRICT_EN.get(x, x)


def num(x) -> str:
    return f"{round(float(x)):,}"


def short(x) -> str:
    """Like ggplot's cut_short_scale labels: 1.2M, 340K."""
    x = float(x)
    for v, s in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= v:
            return f"{x / v:.1f}{s}".replace(".0", "")
    return f"{x:.0f}"


# ---------------------------------------------------------------- volume data
@st.cache_data(show_spinner=False)
def volume_data() -> pd.DataFrame:
    out = []
    for f, d in [("outbound_monthly.csv", "Outbound"), ("inbound_monthly.csv", "Inbound")]:
        df = pd.read_csv(DATA / f, encoding="utf-8-sig")
        m = pd.to_datetime(df["월"].astype(str).str.replace(r"[./]", "-", regex=True).str[:7] + "-01")
        o = pd.DataFrame({"district": df["자치구"].str.strip(),
                          "item": df["품목"].str.strip().map(lambda x: ITEM_EN.get(x, x)),
                          "ym": m.dt.strftime("%Y-%m"), "year": m.dt.year, "mon": m.dt.month,
                          "volume": pd.to_numeric(df["물동량"].astype(str).str.replace(",", ""), errors="coerce"),
                          "direction": d})
        out.append(o[(o.year >= 2018) & (o.year <= 2023)])
    return pd.concat(out, ignore_index=True)


@st.cache_data(show_spinner=False)
def warehouse() -> pd.DataFrame:
    w = pd.read_csv(DATA / "warehouse_area_2021.csv", encoding="utf-8-sig")
    w = w[w["year"] == 2021]
    w = w.assign(district=w["district"].str.strip().str.split().str[-1], area=pd.to_numeric(w["warehouse_area_m2"], errors="coerce"))
    return w.dropna(subset=["area"]).groupby("district", as_index=False)["area"].sum()


# ---------------------------------------------------------------- calendar: 14 days before Seollal / Chuseok
HOL_DATES = [("설날", "2018-02-16"), ("설날", "2019-02-05"), ("설날", "2020-01-25"), ("설날", "2021-02-12"),
             ("설날", "2022-02-01"), ("설날", "2023-01-22"), ("추석", "2018-09-24"), ("추석", "2019-09-13"),
             ("추석", "2020-10-01"), ("추석", "2021-09-21"), ("추석", "2022-09-10"), ("추석", "2023-09-29")]


def _xpos(d: date) -> float:
    n = calendar.monthrange(d.year, d.month)[1]
    return d.month - 0.5 + (d.day - 0.5) / n


@st.cache_data(show_spinner=False)
def holidays() -> pd.DataFrame:
    rows = []
    for name, s in HOL_DATES:
        d = date.fromisoformat(s)
        start = d - timedelta(days=14)
        days = [start + timedelta(days=i) for i in range(14)]
        months = pd.Series([x.strftime("%Y-%m") for x in days]).value_counts()
        pre = sorted(months[months == months.max()].index)[0]
        rows.append(dict(name=name, date=d, year=d.year, start=start, pre_ym=pre, xmin=_xpos(start), xmax=_xpos(d)))
    return pd.DataFrame(rows)


def md(d: date) -> str:
    return f"{calendar.month_abbr[d.month]} {d.day}"


# ---------------------------------------------------------------- forecast results (Step 5 / 6)
def _translate_keys(s):
    if not isinstance(s, str) or s.strip() == "":
        return "none"
    parts = [k.split(" ") for k in s.split(", ")]
    return ", ".join(f"{DISTRICT_EN[p[0]]} ({TASK_EN[p[1]]})" for p in parts)


@st.cache_resource(show_spinner=False)
def forecast() -> dict:
    res = dict(load_rds("forecast_results"))
    res["error_summary"] = res["error_summary"].assign(period=lambda d: d.period.map(PERIOD_EN))
    res["error_by_direction"] = res["error_by_direction"].assign(period=lambda d: d.period.map(PERIOD_EN))
    vi = res["var_importance"].copy()
    vi["variable_en"] = vi["variable"].map(VAR_EN)
    vi["group_en"] = vi["variable_group"].map(GROUP_EN)
    res["var_importance"] = vi
    t5 = res["top5_monthly"].copy()
    t5["ym"] = t5["연월"]
    t5["district_en"] = t5["자치구"].map(DISTRICT_EN)
    t5["task_en"] = t5["direction"].map(TASK_EN)
    res["top5_monthly"] = t5
    hc = res["hit_counts"].copy()
    hc["ym"] = hc["연월"]
    hc["actual_top5_en"] = hc["actual_top5"].map(_translate_keys)
    hc["hit_names_en"] = hc["hit_names"].map(_translate_keys)
    res["hit_counts"] = hc
    return res
