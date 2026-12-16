import os
import streamlit as st
from PIL import Image, ImageOps
from model import LABELS, load_model, predict

st.set_page_config(page_title="Agent Agro", page_icon="🌱", layout="wide")
st.markdown("🌱 **AGENT AGRO**　 /　 Satellite imagery")
st.title("Land classification")
st.write("Upload an RGB satellite patch or scan a larger scene in a grid.")
source, report = st.columns([5, 6], gap="large")
with source:
    file = st.file_uploader("Satellite image", type=["png", "jpg", "jpeg"])
    n = st.select_slider("Grid size", [1, 2, 4, 8], format_func=lambda k: f"{k} × {k}")
    st.caption("Each cell is resized to 64 × 64 pixels. Choose a grid that keeps fields visible.")
    if not file:
        report.info("Your classification and downloadable scores will appear here.")
        st.stop()
    try:
        raw = Image.open(file, formats=["JPEG", "PNG"])
        if raw.width * raw.height > 16000000 or min(raw.size) < n:
            st.error("Use up to 16 megapixels and at least one pixel per grid cell.")
            st.stop()
        im = ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, Image.DecompressionBombError, ValueError):
        st.error("This image could not be read. Try another PNG or JPEG.")
        st.stop()
    st.image(im, caption=f"{im.width} × {im.height} px")

@st.cache_resource
def network(repo):
    return load_model(repo)

with report:
    with st.spinner("Classifying land…"):
        try:
            net = network(os.getenv("AGRO_REPO", ""))
        except Exception as exc:
            st.error(f"Model unavailable ({type(exc).__name__}). Check AGRO_REPO, access and weights.")
            st.stop()
        cells = [im.crop((x*im.width//n, y*im.height//n,
                          (x+1)*im.width//n, (y+1)*im.height//n))
                 for y in range(n) for x in range(n)]
        scores = predict(net, cells)
    labels = scores.argmax(1)
    if n == 1:
        st.header(LABELS[labels[0]])
        for name, value in zip(LABELS, scores[0]):
            st.progress(float(value), text=f"{name} · {value:.2%}")
    else:
        st.metric("Tiles classified as agricultural", f"{labels.mean():.1%}")
        grid = Image.new("RGB", (n, n))
        grid.putdata([(20, 141, 84) if k else (221, 143, 54) for k in labels])
        overlay = grid.resize(im.size, Image.Resampling.NEAREST)
        st.image(Image.blend(im, overlay, .48), caption="Green · Agricultural     |     Amber · Non-agricultural")
    st.caption("Scores reflect model output. Mixed tiles get one label. Tile counts cannot establish acreage or land ownership.")
    csv = "row,column,non_agricultural,agricultural\n" + "".join(
        f"{i//n+1},{i%n+1},{a:.8f},{b:.8f}\n" for i, (a,b) in enumerate(scores))
    st.download_button("Download tile scores", csv, "agent-agro.csv", "text/csv")
