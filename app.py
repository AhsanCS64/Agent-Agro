import hashlib

import streamlit as st
from PIL import Image, ImageOps

from analysis_tools import explain, report, scan, summarize
from model import LABELS, ROOT, LOCAL, load_model
from hub_source import PUBLIC_REPO
from design import MODEL_URL, header, hero, gallery, heading, footer

st.set_page_config(page_title="Agent Agro", page_icon=str(ROOT / "static" / "scout.png"), layout="wide")
ASSETS = ROOT / "assets"
PAGES = ["Dashboard", "Satellite analyzer", "Land coverage", "Model comparison", "Land change"]
SAMPLES = ["Pink fields", "Green fields", "Field boundary", "Built-up area"]
state = st.session_state
state.setdefault("runs", 0)
state.setdefault("tiles", 0)
state.setdefault("last", "No analysis yet")


@st.cache_resource
def network(repo):
    return load_model(repo)


def model():
    try:
        return network("" if LOCAL.is_file() else PUBLIC_REPO)
    except ValueError as exc:
        st.error("Checkpoint checksum mismatch. Select the original best PyTorch checkpoint."
                 if str(exc) == "Unexpected checkpoint checksum" else "Invalid model configuration.")
        st.stop()
    except Exception as exc:
        st.error(f"Model unavailable ({type(exc).__name__}). Could not load the checkpoint from Archmage64/AgentAgro. Please retry.")
        st.stop()


def record(name, tiles):
    state.runs += 1
    state.tiles += tiles
    state.last = name


def metrics(items):
    with st.container(key="stats"):
        for col, (name, value) in zip(st.columns(len(items)), items.items()):
            col.metric(name, value)


def upload(name):
    file = st.file_uploader(name, type=["png", "jpg", "jpeg"])
    if file is None:
        return None
    try:
        with Image.open(file, formats=["JPEG", "PNG"]) as raw:
            if raw.width * raw.height > 16_000_000:
                st.error("Use an image of up to 16 megapixels.")
                st.stop()
            return ImageOps.exif_transpose(raw).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Unable to read this image. Try a different PNG or JPEG.")
        st.stop()


def open_sample(index):
    state.page = PAGES[1]
    state.source = SAMPLES[index]


def navigate(index):
    state.page = PAGES[index]
    if index == 1:
        state.source = "Upload"


def dashboard():
    hero(navigate)
    with st.container(key="gallery"):
        gallery(SAMPLES, open_sample)
    st.html('<div class="section"><h2>At a glance</h2><span>PyTorch CNN</span></div>')
    metrics({"Session analyses": state.runs, "Patches scored": state.tiles,
             "Benchmark accuracy": "99.88%", "Agricultural F1": "0.9988"})
    st.caption(f"Latest activity · {state.last}  /  Benchmark scores come from 6,000 images. "
               "Results may vary by region.")


def analyzer():
    heading("Patch analysis", "Satellite analyzer",
            "Classify a satellite image and see which regions influenced the prediction.")
    source = st.selectbox("Image source", ["Upload"] + SAMPLES, key="source")
    if source == "Upload":
        image = upload("Satellite patch")
        if image is None:
            with st.container(key="gallery"):
                gallery(SAMPLES, open_sample)
            return
    else:
        image = Image.open(ASSETS / f"patch{SAMPLES.index(source)}.png").convert("RGB")
    with st.spinner("Scoring the patch and finding influential regions…"):
        key = ("explain-v2", image.size, hashlib.sha256(image.tobytes()).digest())
        if state.get("patch_key") != key:
            state.patch_result = explain(model(), image)
            state.patch_key = key
            record("Satellite analyzer", 1)
        scores, heat, method = state.patch_result
    image.thumbnail((1280, 1280))
    st.subheader(LABELS[scores.argmax()])
    for col, label, score in zip(st.columns(2), LABELS, scores):
        col.progress(float(score), text=f"{label} · {score:.2%}")
    left, right = st.columns(2)
    left.image(image, caption="Original RGB", width="stretch")
    if heat is None:
        right.info("The classification is complete. Neither Grad-CAM nor masking revealed "
                   "a clear difference between regions, so there is no reliable map to show.")
    else:
        right.image(heat, caption=method, width="stretch")
        if method == "Occlusion sensitivity":
            st.caption("Grad-CAM found no clear region. Warm squares show where hiding part of "
                       "the image changed the gap between class scores most, in either direction.")
        else:
            st.caption("Warm colors show stronger positive contributions to the predicted class. "
                       "The colors are relative to this image.")
    st.caption("The model sees one 64 × 64 patch. Scores are uncalibrated. "
               "The explanation does not identify field boundaries.")


def mapping(change):

    if change:
        heading("Time comparison", "Land change",
                "Compare aligned images of the same location, scale and season. "
                "Only image dimensions are checked. Align the scenes before uploading.")
        images = []
        for col, title in zip(st.columns(2), ["Earlier image", "Later image"]):
            with col:
                im = upload(title)
                if im is not None:
                    st.image(im, caption=title, width="stretch")
                    images.append(im)
        if len(images) != 2:
            return
        if images[0].size != images[1].size:
            st.error("Image dimensions must match. Align the two scenes before uploading.")
            return
    else:
        heading("Scene analysis", "Land coverage",
                "Map agricultural land across an entire scene. Each tile gets its own prediction.")
        scene = upload("Satellite scene")
        if scene is None:
            st.caption("PNG or JPEG · Up to 16 megapixels · Automatic 64 × 64 tiling or a custom grid")
            return
        images = [scene]
    w, h = images[0].size
    grid = st.selectbox("Tiling", [0] + [k for k in (2,4,8) if k <= min(w,h)],
                        format_func=lambda k: f"{k} × {k} grid" if k else "Automatic · 64 × 64 px")
    count = grid**2 if grid else ((w+63)//64)*((h+63)//64)
    st.caption(f"{w} × {h} px · {count:,} tiles per image. " +
               ("Grid cells resize to 64 × 64." if grid else "Edge padding is excluded from area totals."))
    if count > 4096:
        st.warning("Use a fixed grid or crop the image to keep the scan within 4,096 tiles.")
        return
    key = (grid,w,h,*(hashlib.sha256(im.tobytes()).digest() for im in images))
    if st.button("Compare scenes" if change else "Analyze coverage", type="primary"):
        net = model()
        bar = st.progress(0.)
        scans = []
        for i, im in enumerate(images):
            scans.append(scan(net, im, grid, lambda p: bar.progress((i+p)/len(images))))
        bar.empty()
        state.scan_data = scans
        state.scan_key = key
        record("Land change" if change else "Land coverage", count*len(images))
    if state.get("scan_key") != key:
        return
    stats, overlay, csv = summarize(images[-1], *state.scan_data)
    metrics({name:f"{v:.2%}" for name,v in stats.items()})
    if change:
        st.subheader(f"Net change · {(stats['Later']-stats['Earlier'])*100:+.2f} percentage points")
        legend = "Teal = gain | Red = loss | Blue = stable agricultural | Gray = stable non-agricultural"
        st.image(overlay, caption=legend, width="stretch")
    else:
        legend = "Green = agricultural | Amber = non-agricultural"
        left, right = st.columns(2)
        left.image(images[0], caption="Original scene", width="stretch")
        right.image(overlay, caption=legend, width="stretch")

    st.caption("Estimates use pixel area, not acreage. A single label represents each tile. "
               "Clouds, season and misalignment can mimic conversion.")
    left, right = st.columns(2)
    left.download_button("Download tile CSV", csv, "agent-agro.csv", "text/csv")
    right.download_button("Download printable report", report(stats, overlay, legend, count),
                          "agent-agro.html", "text/html")


def comparison():
    heading("Benchmark", "Model comparison",
            "Both models were evaluated on 3,000 agricultural and 3,000 non-agricultural images. "
            "Precision, recall and F1 refer to the agricultural class.")
    st.link_button("View models on Hugging Face", MODEL_URL, icon=":material/open_in_new:")
    metrics({"Keras errors": "45", "PyTorch errors": "7", "Images evaluated": "6,000"})
    st.table({"Metric":["Accuracy","Precision","Recall","F1","ROC AUC (rounded)"],
              "Keras":["99.25%","1.0000","0.9850","0.9924","1.0000"],
              "PyTorch":["99.88%","0.9983","0.9993","0.9988","1.0000"]})
    st.subheader("Confusion matrices and ROC curves")
    st.caption("Rows show actual classes. Columns show predictions. Rounded AUC can hide differences.")
    for i, (col, name, tn, fn) in enumerate(zip(st.columns(2), ["Keras","PyTorch"], [3000,2995], [45,2])):
        col.markdown(f"**{name}**")
        col.table({"Actual":["Non-agri","Agri"], "Non-agri":[tn,fn], "Agri":[3000-tn,3000-fn]})
        col.image(str(ASSETS / f"roc{i}.png"), width="stretch")
    st.subheader("Architecture")
    st.write("Both networks use six convolutional blocks with 32 to 1,024 channels, "
             "max pooling, batch normalization and global average pooling.")
    st.table({"Layer":["Input scaling","Dense widths","Output"],
              "Keras":["RGB ÷ 255","64 → 128 → 256 → 512 → 1024 → 2048","One sigmoid score"],
              "PyTorch":["ImageNet normalization","2048","Two logits with softmax"]})
    st.caption("The live app uses PyTorch. The tables show saved evaluation results. "
               "These scores do not establish performance on new regions.")


page = header(PAGES)
if page == PAGES[0]:
    dashboard()
elif page == PAGES[1]:
    analyzer()
elif page == PAGES[3]:
    comparison()
else:
    mapping(page == PAGES[4])
footer()
