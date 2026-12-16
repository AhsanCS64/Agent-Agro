"""Shared presentation for the five workspaces."""
import base64
from pathlib import Path

import streamlit as st

from hub_source import PUBLIC_REPO

ROOT = Path(__file__).resolve().parent
GITHUB = "https://github.com/AhsanCS64"
LINKEDIN = "https://www.linkedin.com/in/h-m-ahsan-habib-kushal-0263731a1/"
MODEL_URL = f"https://huggingface.co/{PUBLIC_REPO}"
SOCIAL = f"""
<div class="profiles">
<a href="{GITHUB}" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub">
<img alt="" src="app/static/github.svg"></a>
<a href="{LINKEDIN}" target="_blank" rel="noopener noreferrer" aria-label="LinkedIn" title="LinkedIn">
<img alt="" src="app/static/linkedin.svg"></a>
<a href="{MODEL_URL}" target="_blank" rel="noopener noreferrer" aria-label="Hugging Face" title="Hugging Face">&#x1F917;</a>
</div>"""


def header(pages):
    st.html(ROOT / "style.css")
    with st.container(key="topbar"):
        brand, menu, links = st.columns([2, 5.5, 1.5], vertical_alignment="center")
        brand.html('<div class="brand"><img src="app/static/scout.png" alt="">Agent<span>Agro</span></div>')
        with menu:
            page = st.radio("Workspace", pages, horizontal=True, key="page",
                            label_visibility="collapsed",
                            format_func=dict(zip(pages, ["Overview", "Analyzer", "Coverage", "Models", "Change"])).get)
        links.html(SOCIAL)
    return page


def heading(category, title, description):
    st.html(f'<div class="intro"><img alt="" src="app/static/scout.png"><div class="kicker">{category}</div>'
            f'<h1>{title}</h1><p>{description}</p></div>')


def hero(navigate):
    with st.container(key="hero"):
        st.html("""
        <div class="orbit"><img alt="Agent Agro orbital farm scout" src="app/static/scout.png"></div>
        <div class="kicker">Satellite imagery analysis</div>
        <h1 class="display">Explore farmland<br><em>from orbit.</em></h1>
        <p class="lead">Identify agricultural land, measure its share of a scene and track changes between satellite images.</p>""")
        with st.container(horizontal=True, key="actions"):
            st.button("Analyze image", icon=":material/center_focus_strong:", type="primary",
                      on_click=navigate, args=(1,))
            st.button("Map coverage", icon=":material/grid_view:", on_click=navigate, args=(2,))


def gallery(samples, callback):
    st.html('<div class="section"><h2>Sample imagery</h2><span>RGB &nbsp; / &nbsp; 64 × 64 PX</span></div>')
    for i, col in enumerate(st.columns(4)):
        data = base64.b64encode((ROOT / "assets" / f"patch{i}.png").read_bytes()).decode()
        st.html(f"""<style>.st-key-sample{i} button {{
            background-image:linear-gradient(180deg,#08101b00 24%,#050c17ef 100%),
            url(data:image/png;base64,{data}) !important;}}</style>""")
        col.button(samples[i], key=f"sample{i}", on_click=callback, args=(i,), width="stretch")


def footer():
    st.html(f"""<div class="foot"><span>Agent Agro &nbsp; / &nbsp; H M AHSAN HABIB KUSHAL</span>
    <div><a target="_blank" rel="noopener" href="{GITHUB}">GitHub ↗</a>
    <a target="_blank" rel="noopener" href="{LINKEDIN}">LinkedIn ↗</a>
    <a target="_blank" rel="noopener" href="{MODEL_URL}">Hugging Face ↗</a></div></div>""")
