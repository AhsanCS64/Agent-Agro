"""Shared presentation for the five workspaces."""
import base64
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
GITHUB = "https://github.com/AhsanCS64"
LINKEDIN = "https://www.linkedin.com/in/h-m-ahsan-habib-kushal-0263731a1/"
SOCIAL = f"""
<div class="profiles">
<a href="{GITHUB}" target="_blank" rel="noopener noreferrer" aria-label="GitHub" title="GitHub">
<svg viewBox="0 0 24 24"><path d="M12 .7a11.6 11.6 0 0 0-3.67 22.6c.58.1.79-.25.79-.56v-2.15c-3.22.7-3.9-1.37-3.9-1.37-.53-1.34-1.29-1.7-1.29-1.7-1.05-.72.08-.71.08-.71 1.16.08 1.77 1.19 1.77 1.19 1.04 1.77 2.71 1.26 3.37.96.11-.75.41-1.26.74-1.55-2.57-.29-5.28-1.28-5.28-5.73 0-1.27.46-2.3 1.19-3.11-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.19 1.19a11.02 11.02 0 0 1 5.8 0c2.21-1.5 3.18-1.19 3.18-1.19.64 1.59.24 2.77.12 3.06.74.81 1.19 1.84 1.19 3.11 0 4.46-2.72 5.43-5.3 5.72.42.36.79 1.06.79 2.14v3.2c0 .31.21.67.8.56A11.6 11.6 0 0 0 12 .7Z"/></svg></a>
<a href="{LINKEDIN}" target="_blank" rel="noopener noreferrer" aria-label="LinkedIn" title="LinkedIn">
<svg viewBox="0 0 24 24"><path d="M21 1H3C2 1 1 2 1 3v18c0 1 1 2 2 2h18c1 0 2-1 2-2V3c0-1-1-2-2-2ZM8 20H4.6V9H8ZM6.3 7.5a2 2 0 1 1 0-4 2 2 0 0 1 0 4ZM20 20h-3.4v-5.4c0-1.3 0-3-1.8-3s-2.1 1.4-2.1 2.9V20H9.3V9h3.3v1.5a3.6 3.6 0 0 1 3.3-1.8c3.5 0 4.1 2.3 4.1 5.3Z"/></svg></a>
</div>"""


def header(pages):
    st.html(ROOT / "style.css")
    with st.container(key="topbar"):
        brand, menu, links = st.columns([2, 6, 1], vertical_alignment="center")
        brand.html('<div class="brand"><img src="app/static/scout.png" alt="">Agent<span>Agro</span></div>')
        with menu:
            page = st.radio("Workspace", pages, horizontal=True, key="page",
                            label_visibility="collapsed",
                            format_func=dict(zip(pages, ["Overview", "Analyzer", "Coverage", "Models", "Change"])).get)
        links.html(SOCIAL)
    return page


def heading(category, title, description):
    st.html(f'<div class="intro"><div class="kicker">{category}</div>'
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
    st.html(f"""<div class="foot"><span>Agent Agro &nbsp; / &nbsp; H. M. Ahsan Habib</span>
    <div><a target="_blank" rel="noopener" href="{GITHUB}">GitHub ↗</a>
    <a target="_blank" rel="noopener" href="{LINKEDIN}">LinkedIn ↗</a></div></div>""")
