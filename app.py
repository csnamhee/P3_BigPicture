"""Big Picture · Project 3 (Python Streamlit version of our R Shiny app).

Run locally:  streamlit run app.py
Tabs: PCA, Data 1, Data 2, AI (same content and pre-computed results as the R Shiny app).
"""
import streamlit as st

APP_TITLE = "Big Picture"
st.set_page_config(page_title=APP_TITLE, page_icon="📦", layout="wide")

from common import inject_css  # noqa: E402
import tab_ai  # noqa: E402
import tab_data1  # noqa: E402
import tab_data2  # noqa: E402
import tab_pca  # noqa: E402

inject_css()
st.markdown(f"<div style='font-size:22px;font-weight:700;margin-bottom:4px'>{APP_TITLE}</div>", unsafe_allow_html=True)

t_pca, t_d1, t_d2, t_ai = st.tabs(["PCA", "Data 1", "Data 2", "AI"])
with t_pca:
    tab_pca.render()
with t_d1:
    tab_data1.render()
with t_d2:
    tab_data2.render()
with t_ai:
    tab_ai.render()
