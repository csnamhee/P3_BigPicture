"""AI tab: ethics statement, what AI did and what we did in each tab, reflection and contribution."""
import json

import streamlit as st

from common import DATA, html

STREAMLIT_NOTE = (
    "This Python Streamlit app rebuilds our R Shiny app with the same tabs, steps, plots and pre-computed results. "
    "AI translated the R Shiny code into Python and Streamlit; Namhee Kim directed the work and checked every tab "
    "against the R Shiny app."
)


@st.cache_data(show_spinner=False)
def _content():
    with open(DATA / "ai_content.json", encoding="utf-8") as fh:
        return json.load(fh)


def _section(member, labels):
    for s in member["sections"]:
        if s["label"] in labels:
            return s
    return None


def render():
    c = _content()
    html('''<div class="hero"><div class="eb">AI · HOW WE USED AI</div><h1>How Our Team Worked with AI</h1>
         <p>Our ethics statement, what AI did and what we did in each tab, and each member's reflection and contribution.</p></div>''')

    t1, t2, t3, t4 = st.tabs(["1. Ethics", "2. AI vs. us, by tab", "3. Reflection", "4. Contribution"])

    with t1:
        html(f'<div class="quote">“{c["ethics"]}”</div>')
        names = [m["name"] for m in c["members"]]
        cells = "".join(
            f'<div style="border-bottom:2px solid #1f2937;padding:6px 4px">'
            f'<div style="font-family:\'Brush Script MT\',\'Segoe Script\',\'Snell Roundhand\',cursive;font-size:24px">{n}</div>'
            f'<div style="font-size:12px;font-weight:600;color:#374151;border-top:1px solid #e5e7eb;padding-top:4px">{n}</div></div>'
            for n in names)
        html(f'<div class="card"><div class="eb">SIGNED BY</div>'
             f'<div style="display:grid;grid-template-columns:repeat({len(names)},1fr);gap:14px;margin-top:8px">{cells}</div></div>')

    with t2:
        html(f'<div class="guide">{STREAMLIT_NOTE}</div>')
        for t in c["tabs"]:
            html(f'''<div class="card"><b style="font-size:16px">{t["tab"]} tab</b>
                 <div class="note" style="margin-bottom:8px"><b style="display:inline">By</b> {t["by"]}</div>
                 <div class="ins-grid">
                   <div class="cell"><b>What AI did</b>{t["ai"]}</div>
                   <div class="cell"><b>What we did</b>{t["we"]}</div></div></div>''')
        with st.expander("Full notes from each member"):
            for m in c["members"]:
                ai = _section(m, ["What AI did"])
                we = _section(m, ["What I did", "What we did"])
                html(f'''<div class="eb" style="margin-top:12px">{m["name"]} · {m["role"]}</div><div class="ins-grid">
                     <div class="cell"><b>What AI did</b>{ai["html"] if ai else "<i>Not submitted yet</i>"}</div>
                     <div class="cell"><b>What I / we did</b>{we["html"] if we else "<i>Not submitted yet</i>"}</div></div>''')

    for tab, label in [(t3, "Reflection"), (t4, "Contribution")]:
        with tab:
            for m in c["members"]:
                s = _section(m, [label])
                html(f'''<div class="card"><b style="font-size:16px">{m["name"]}</b>
                     <div class="note" style="margin-bottom:6px">{m["role"]}</div>
                     {s["html"] if s else "<i>Not submitted yet</i>"}</div>''')
