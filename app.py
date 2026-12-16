import hashlib
import os

import streamlit as st
from PIL import Image, ImageOps

from analysis_tools import explain, report, scan, summarize
from model import LABELS, ROOT, LOCAL, load_model
from huggingface_hub.errors import EntryNotFoundError, HFValidationError, RepositoryNotFoundError

st.set_page_config(page_title="Agent Agro", page_icon="🌱", layout="wide")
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
        repo = os.getenv("AGRO_REPO", "").strip()
        if not repo and not LOCAL.exists():
            st.error("Missing AGRO_REPO. Set it to the Hugging Face model repository in Streamlit secrets.")
            st.stop()
        return network(repo)
    except HFValidationError:
        st.error("Invalid AGRO_REPO. Use owner/repository or a Hugging Face model URL. Keep the token in HF_TOKEN.")
        st.stop()
    except RepositoryNotFoundError:
        st.error("Repository inaccessible. Check the repository name and HF_TOKEN read access.")
        st.stop()
    except EntryNotFoundError:
        st.error("Checkpoint unavailable. Set AGRO_REPO to the Hugging Face file page for the best PyTorch checkpoint.")
        st.stop()
    except ValueError as exc:
        st.error("Checkpoint checksum mismatch. Select the original best PyTorch checkpoint."
                 if str(exc) == "Unexpected checkpoint checksum" else "Invalid model configuration.")
        st.stop()
    except Exception as exc:
        st.error(f"Model unavailable ({type(exc).__name__}). Check AGRO_REPO, access and weights.")
        st.stop()


def record(name, tiles):
    state.runs += 1
    state.tiles += tiles
    state.last = name


def metrics(items):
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


def dashboard():
    st.title("Explore agricultural land")
    st.write("Classify a satellite patch, map a larger scene or compare the same location over time. "
             "Agent Agro uses a PyTorch CNN trained on 64 × 64 RGB patches.")
    st.subheader("Try a satellite patch")
    for i, col in enumerate(st.columns(4)):
        col.image(str(ASSETS / f"patch{i}.png"), width="stretch")
        col.button(SAMPLES[i], on_click=open_sample, args=(i,), width="stretch")
    st.caption("IBM AI Capstone · Samples extracted from the M1L2 notebook figure.")
    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("This session")
        metrics({"Analyses": state.runs, "Patches scored": state.tiles})
        st.caption(f"Latest activity · {state.last}")
    with right:
        st.subheader("PyTorch benchmark")
        metrics({"Accuracy": "99.88%", "Agricultural F1": "0.9988"})
        st.caption("6,000 course images · Results may differ on new imagery.")


def analyzer():
    st.title("Satellite image analyzer")
    source = st.selectbox("Image source", ["Upload"] + SAMPLES, key="source")
    if source == "Upload":
        image = upload("Satellite patch")
        if image is None:
            st.info("Choose a sample above or drop an RGB image here.")
            return
    else:
        image = Image.open(ASSETS / f"patch{SAMPLES.index(source)}.png").convert("RGB")
    with st.spinner("Scoring the patch and computing Grad-CAM…"):
        key = (image.size, hashlib.sha256(image.tobytes()).digest())
        if state.get("patch_key") != key:
            state.patch_result = explain(model(), image)
            state.patch_key = key
            record("Satellite analyzer", 1)
        scores, heat = state.patch_result
    image.thumbnail((1280, 1280))
    st.subheader(LABELS[scores.argmax()])
    for col, label, score in zip(st.columns(2), LABELS, scores):
        col.progress(float(score), text=f"{label} · {score:.2%}")
    left, right = st.columns(2)
    left.image(image, caption="Original RGB", width="stretch")
    if heat is not None:
        right.image(heat, caption="Grad-CAM · Predicted class", width="stretch")
    else:
        right.info("No positive activation for this prediction.")
    st.caption("Warm colors show stronger positive contributions to the predicted class at the fourth "
               "convolution. The model sees one resized 64 × 64 patch. Scores are uncalibrated.")


def mapping(change):
    st.title("Land change analysis" if change else "Land coverage")
    if change:
        st.write("Use aligned images of the same location, extent, resolution and season. "
                 "The app checks dimensions only. It cannot register imagery.")
        images = []
        for col, title in zip(st.columns(2), ["Earlier image", "Later image"]):
            with col:
                im = upload(title)
                if im is not None:
                    st.image(im, caption=title, width=320)
                    images.append(im)
        if len(images) != 2:
            return
        if images[0].size != images[1].size:
            st.error("Image dimensions must match. Align the two scenes before uploading.")
            return
    else:
        scene = upload("Satellite scene")
        if scene is None:
            st.info("Upload a PNG or JPEG up to 16 megapixels for a tile-by-tile map.")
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
    else:
        legend = "Green = agricultural | Amber = non-agricultural"
        st.image(images[0], caption="Original scene", width=320)
    st.image(overlay, caption=legend, width="stretch")
    st.caption("Estimates use pixel area, not acreage. A single label represents each tile. "
               "Clouds, season and misalignment can mimic conversion.")
    left, right = st.columns(2)
    left.download_button("Download tile CSV", csv, "agent-agro.csv", "text/csv")
    right.download_button("Download printable report", report(stats, overlay, legend, count),
                          "agent-agro.html", "text/html")


def comparison():
    st.title("Model comparison")
    st.write("IBM AI Capstone · M2L3 evaluation on 3,000 agricultural and 3,000 non-agricultural "
             "images. Precision, recall and F1 use agricultural as the positive class.")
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
    st.caption("Saved course results. The live app runs PyTorch only. "
               "These scores do not establish performance on new regions.")


with st.sidebar:
    st.title("🌱 Agent Agro")
    page = st.radio("Workspace", PAGES, key="page")
    st.divider()
    st.caption("IBM AI Capstone · Land classification")
    st.caption("Uploads are processed on the server. Results last for this session.")
if page == PAGES[0]:
    dashboard()
elif page == PAGES[1]:
    analyzer()
elif page == PAGES[3]:
    comparison()
else:
    mapping(page == PAGES[4])
