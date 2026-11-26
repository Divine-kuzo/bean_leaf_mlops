import base64
import html
import io
import os
import zipfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
LABELS = {"angular_leaf_spot": "Angular leaf spot", "bean_rust": "Bean rust", "healthy": "Healthy"}
UMBER, FOREST, ALABASTER = "#3e2723", "#1b4332", "#f6f3ec"

st.set_page_config(page_title="Bean Leaf Atelier", layout="wide")

def encode(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def sample_leaf():
    for split in ["test", "train"]:
        paths = sorted((DATA_DIR / split / "healthy").glob("*.jpg"))
        if paths:
            return Image.open(paths[0]).convert("RGB")
    return Image.new("RGB", (500, 500), FOREST)


@st.cache_data
def backdrop():
    field = ImageOps.fit(sample_leaf(), (900, 600)).filter(ImageFilter.GaussianBlur(5))
    return encode(ImageEnhance.Brightness(field).enhance(0.8))


st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,500&family=Karla:wght@400;600&display=swap');
.stApp {{ background: linear-gradient(rgba(14,48,32,.84), rgba(10,34,23,.93)), url("{backdrop()}") center / cover fixed; color: {ALABASTER}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"] {{ display: none; }}
.block-container {{ max-width: 1180px; padding-top: 2rem; }}
html, body, .stApp p, .stApp label, .stApp button {{ font-family: 'Karla', sans-serif; }}
.stApp h1, .stApp h2, .stApp h3 {{ font-family: 'Fraunces', Georgia, serif; font-weight: 300; color: {ALABASTER}; }}
.masthead {{ text-align: center; }}
.masthead h1 {{ font-size: 2.3rem; margin: 0; padding: 0; }}
.masthead p {{ color: #b7d3b0; }}
.scope svg {{ width: 100%; height: auto; display: block; }}
.scope text {{ font-family: 'Karla', sans-serif; fill: #cfe3c8; }}
.scope .value {{ font-family: 'Fraunces', Georgia, serif; font-size: 30px; fill: #ffffff; }}
.scope .callout {{ cursor: pointer; }}
.scope .lead {{ fill: none; stroke: #a9d18e; stroke-width: 1.3; stroke-dasharray: 5 4; animation: flow 1.4s linear infinite; }}
.scope .node {{ fill: #a9d18e; }}
.scope .plate {{ fill: rgba(62,39,35,.0); }}
.scope .callout:hover .plate {{ fill: rgba(62,39,35,.78); }}
.scope .callout:hover .lead {{ stroke: #ffffff; stroke-width: 2.4; }}
.scope .orbit {{ fill: none; stroke: #a9d18e; stroke-width: 2; stroke-dasharray: 3 12; transform-origin: 500px 280px; animation: turn 40s linear infinite; }}
.scope .sweep {{ stroke: #d8f3c4; stroke-width: 2; opacity: .75; animation: sweep 3.2s ease-in-out infinite alternate; }}
@keyframes flow {{ to {{ stroke-dashoffset: -18; }} }}
@keyframes turn {{ to {{ transform: rotate(360deg); }} }}
@keyframes sweep {{ from {{ transform: translateY(-170px); }} to {{ transform: translateY(170px); }} }}
@media (prefers-reduced-motion: reduce) {{ .scope * {{ animation: none !important; }} }}
.stButton button {{ background: {UMBER} !important; border: 1px solid #a9d18e; border-radius: 999px; padding: .55rem 1.6rem; }}
.stButton button p {{ color: {ALABASTER} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: rgba(246,243,236,.08); border: 1px dashed #a9d18e; }}
.stTabs [aria-selected="true"] p {{ color: #d8f3c4; font-weight: 600; }}
</style>
""", unsafe_allow_html=True)


def pick(payload, *keys, default=None):
    for key in keys:
        if isinstance(payload, dict) and payload.get(key) is not None:
            return payload[key]
    return default


def call(method, path, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", **kwargs)
        response.raise_for_status()
        return response.json(), None
    except requests.HTTPError:
        return None, f"The API returned {response.status_code}: {response.text[:300]}"
    except (requests.RequestException, ValueError) as error:
        return None, f"Could not reach the API at {API_URL}. {error}"


def as_fractions(payload):
    scores = pick(payload, "probabilities", "probability_distribution", "all_probabilities", default={})
    if isinstance(scores, list):
        scores = dict(zip(CLASSES, scores))
    confidence = pick(payload, "confidence", "confidence_score")
    total = sum(float(v) for v in scores.values())
    scale = 100 if total > 1.5 or (confidence or 0) > 1 else 1
    fixed = dict(payload, probabilities={k: float(v) / scale for k, v in scores.items()})
    if confidence is not None:
        fixed.update(confidence=float(confidence) / scale, confidence_score=None)
    return fixed


def format_uptime(value):
    if not isinstance(value, (int, float)):
        return str(value) if value else "n/a"
    hours, rest = divmod(int(value), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def callout(index, name, value, note):
    left = index < 3
    row = index % 3
    y = [100, 280, 460][row]
    edge = 240 if left else 760
    tip = [(398, 190), (345, 280), (398, 370)][row]
    if not left:
        tip = (1000 - tip[0], tip[1])
    elbow = edge + (60 if left else -60)
    x = 20 if left else 980
    anchor = "start" if left else "end"
    box = 10 if left else 750
    return (f'<g class="callout"><title>{html.escape(note)}</title>'
            f'<rect class="plate" x="{box}" y="{y - 48}" width="240" height="82" rx="14"/>'
            f'<path class="lead" d="M{x} {y} H{edge} L{elbow} {y} L{tip[0]} {tip[1]}"/>'
            f'<circle class="node" cx="{tip[0]}" cy="{tip[1]}" r="5"/>'
            f'<text class="value" x="{x}" y="{y - 12}" text-anchor="{anchor}">{html.escape(value)}</text>'
            f'<text x="{x}" y="{y + 22}" font-size="15" text-anchor="{anchor}">{html.escape(name)}</text></g>')


@st.fragment(run_every=10)
def leaf_scope(image, result):
    health, error = call("get", "/health", timeout=5)
    if error:
        st.error(error)
    health = health or {}
    metrics = pick(health, "metrics", "latest_metrics", default={})
    ready = pick(health, "model_ready", "model_loaded", "ready")

    def score(key):
        return f"{metrics[key]:.1%}" if metrics.get(key) is not None else "n/a"

    items = [("Accuracy (model score)", score("accuracy"), "Share of evaluation images classified correctly"),
             ("Precision (model score)", score("precision"), "How often a predicted class is right, weighted by class"),
             ("Recall (model score)", score("recall"), "Share of each class that is found, weighted by class")]
    if result:
        scores = pick(result, "probabilities", "probability_distribution", "all_probabilities", default={})
        if isinstance(scores, list):
            scores = dict(zip(CLASSES, scores))
        items += [(LABELS[c], f"{scores[c]:.1%}" if c in scores else "n/a", "Probability for this leaf") for c in CLASSES]
    else:
        state = "Offline" if not health else {True: "Ready", False: "Not ready"}.get(ready, "Online")
        items += [("F1 score (model score)", score("f1_score"), "Balance of precision and recall"),
                  ("API uptime", format_uptime(pick(health, "uptime_seconds", "uptime")), "Time since the API started"),
                  ("Model status", state, "Reported by the health endpoint")]
    photo = encode(ImageOps.fit(image or sample_leaf(), (600, 600)))
    parts = "".join(callout(i, *item) for i, item in enumerate(items))
    st.markdown('<div class="scope"><svg viewBox="0 0 1000 560" xmlns="http://www.w3.org/2000/svg">'
            '<defs><clipPath id="lens"><circle cx="500" cy="280" r="175"/></clipPath></defs>'
            f'<image href="{photo}" x="325" y="105" width="350" height="350" clip-path="url(#lens)"/>'
            '<g clip-path="url(#lens)"><line class="sweep" x1="320" x2="680" y1="280" y2="280"/></g>'
            '<circle cx="500" cy="280" r="175" fill="none" stroke="#d8f3c4" stroke-width="2"/>'
            '<circle class="orbit" cx="500" cy="280" r="190"/>'
            '<path d="M500 72V100 M500 460V488" stroke="#d8f3c4" stroke-width="2"/>'
            f'{parts}</svg></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner="Measuring leaf images")
def dataset_features(root):
    rows = []
    for split in ["train", "test"]:
        for cls in CLASSES:
            for path in sorted((Path(root) / split / cls).glob("*.jpg")):
                pixels = np.asarray(Image.open(path).convert("RGB").resize((96, 96)), dtype=float)
                red, green, blue = pixels.reshape(-1, 3).mean(axis=0)
                gray = pixels @ np.array([0.299, 0.587, 0.114])
                rows.append({"split": split, "class": LABELS[cls],
                             "green_share": green / max(red + green + blue, 1),
                             "brightness": gray.mean(), "contrast": gray.std()})
    return pd.DataFrame(rows)


def bar(frame, field, title):
    colors = alt.Scale(domain=list(LABELS.values()), range=["#b98b6f", "#d99a4e", "#a9d18e"])
    chart = alt.Chart(frame).mark_bar().encode(
        x=alt.X("class:N", title=None, sort=list(LABELS.values()), axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{field}:Q", title=title),
        color=alt.Color("class:N", scale=colors, legend=None),
        tooltip=["class", alt.Tooltip(f"{field}:Q", format=".3f")],
    ).properties(height=280, background="transparent").configure_view(strokeOpacity=0).configure_axis(labelColor=ALABASTER, titleColor=ALABASTER, gridOpacity=0.15, labelFontSize=13)
    st.altair_chart(chart, width="stretch", theme=None)


def ranking(summary, field, digits):
    ordered = summary.sort_values(field, ascending=False)
    return ", then ".join(f"{r['class']} ({r[field]:.{digits}f})" for _, r in ordered.iterrows())


st.markdown('<div class="masthead"><h1>Bean Leaf Atelier</h1>'
            '<p>A field study of angular leaf spot, bean rust and healthy bean leaves.</p></div>',
            unsafe_allow_html=True)
diagnose, study, retrain = st.tabs(["Diagnose", "Dataset study", "Retrain"])

with diagnose:
    stage = st.container()
    left, right = st.columns(2, gap="large")
    image, result = None, None
    with left:
        upload = st.file_uploader("Leaf photograph", type=["jpg", "jpeg", "png"])
    if upload:
        image = Image.open(upload).convert("RGB")
        if st.session_state.get("scanned") == upload.file_id:
            result = st.session_state.get("result")
    with right:
        if not upload:
            st.write("Upload one close, evenly lit photograph of a bean leaf. "
                     "The lens shows a sample leaf until then. Hover over a reading to learn what it means.")
        elif st.button("Scan leaf"):
            files = {"file": (upload.name, upload.getvalue(), upload.type)}
            response, error = call("post", "/predict", files=files, timeout=60)
            if error:
                st.error(error)
            else:
                result = as_fractions(response)
                st.session_state.update(scanned=upload.file_id, result=result)
        if result:
            label = pick(result, "predicted_class", "prediction", "class", "label", default="unknown")
            confidence = pick(result, "confidence", "confidence_score")
            st.markdown(f"## {LABELS.get(label, label)}")
            if confidence is not None:
                st.write(f"Confidence {confidence:.1%}")
            latency = pick(result, "latency_ms", "inference_latency_ms", "inference_time_ms")
            if latency is not None:
                st.write(f"Inference time {latency:.0f} ms")
            st.caption("The model only knows these three classes, so any other image is still assigned to one of them.")
    with stage:
        leaf_scope(image, result)

with study:
    features = dataset_features(str(DATA_DIR))
    if features.empty:
        st.warning(f"No images found under {DATA_DIR}.")
    else:
        split = st.radio("Split", sorted(features["split"].unique(), reverse=True), horizontal=True)
        subset = features[features["split"] == split]
        summary = subset.groupby("class").agg(
            images=("split", "size"), green_share=("green_share", "mean"),
            brightness=("brightness", "mean"), contrast=("contrast", "mean")).reset_index()

        st.subheader("1. Class balance")
        bar(summary, "images", "Images")
        ratio = summary["images"].max() / summary["images"].min()
        st.write(f"The largest class is {ratio:.2f} times the size of the smallest. "
                 + ("The classes are close to balanced, so accuracy is unlikely to be inflated by one dominant class."
                    if ratio < 1.2 else "This imbalance means per-class recall matters more than accuracy."))

        st.subheader("2. Green channel share")
        bar(summary, "green_share", "Mean green share of RGB")
        st.write(f"From highest to lowest: {ranking(summary, 'green_share', 3)}. "
                 "Discolouration can lower this share, but soil and background also affect it, "
                 "so small gaps do not separate the classes on their own.")

        st.subheader("3. Brightness")
        bar(summary, "brightness", "Mean luminance (0-255)")
        st.write(f"From brightest to darkest: {ranking(summary, 'brightness', 1)}. "
                 "Gaps here may come from lighting in the field rather than disease, "
                 "so new photographs should cover varied light.")

        st.subheader("4. Contrast")
        bar(summary, "contrast", "Mean luminance standard deviation")
        st.write(f"From most to least varied: {ranking(summary, 'contrast', 1)}. "
                 "Contrast reflects lesions, leaf veins, shadows and background together.")

with retrain:
    st.subheader("Add labelled images")
    st.write("Upload a ZIP with the folders angular_leaf_spot, bean_rust and healthy. "
             "Use new images, never the test set, or the reported scores stop being meaningful.")
    archive = st.file_uploader("Training batch", type=["zip"])
    if archive:
        try:
            with zipfile.ZipFile(io.BytesIO(archive.getvalue())) as bundle:
                names = [n for n in bundle.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
            counts = {LABELS[c]: sum(c in Path(n).parts for n in names) for c in CLASSES}
        except zipfile.BadZipFile:
            st.error("This file is not a valid ZIP archive.")
        else:
            st.table(pd.DataFrame({"Class": counts.keys(), "Images": counts.values()}))
            confirmed = st.checkbox("These images are not part of the test set")
            if st.button("Start retraining", disabled=not (confirmed and all(counts.values()))):
                files = {"file": (archive.name, archive.getvalue(), "application/zip")}
                with st.spinner("Retraining. Keep this page open."):
                    result, error = call("post", "/upload-retrain", files=files, timeout=1800)
                if error:
                    st.error(error)
                else:
                    st.success("Retraining finished.")
                    st.json(result)
