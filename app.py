"""EcoSort web app.

Run:  streamlit run app.py
"""

import base64
import csv
import html
import io
import json
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))
from config import CLASSES, LOW_CONFIDENCE, MODEL_DIR, RESULTS_DIR, SORTING_TIPS  # noqa: E402
from predict import predict_image  # noqa: E402

st.set_page_config(page_title="EcoSort", layout="wide", initial_sidebar_state="collapsed")

INK, BLUE, GREEN, AMBER, RED, GRAY, LINE = "#202124", "#1A73E8", "#188038", "#E37400", "#D93025", "#5F6368", "#DADCE0"

DEMOS = {
    "Plastic container": ROOT / "demo_photos" / "plastic316.jpg",
    "Glass jar": ROOT / "demo_photos" / "glass269.jpg",
    "Trash item": ROOT / "demo_photos" / "trash66.jpg",
}

st.markdown(f"""
<style>
  #MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
  .stApp, .stApp .stMarkdown, .stApp .stMarkdown *, .stApp label, .stApp button {{ font-family: Arial, Helvetica, sans-serif; }}
  .block-container {{ max-width: 1240px; padding: 5.6rem 2rem 3rem 2rem; }}
  .topbar {{ position: fixed; top: 0; left: 0; right: 0; height: 60px; background: {INK}; z-index: 1000;
            display: flex; align-items: center; justify-content: space-between; padding: 0 2.4rem; }}
  .topbar .brand {{ color: #FFFFFF; font-size: 22px; font-weight: 700; }}
  .topbar .brand span {{ color: #8AB4F8; }}
  .topbar .meta {{ color: #FFFFFF; font-size: 14px; }}
  /* tabs */
  [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {LINE}; }}
  button[data-baseweb="tab"] {{ height: 52px; padding: 0 20px; background: transparent; }}
  button[data-baseweb="tab"] p {{ font-size: 16px; font-weight: 700; color: {GRAY}; }}
  button[data-baseweb="tab"][aria-selected="true"] p {{ color: {BLUE}; }}
  [data-baseweb="tab-highlight"] {{ background: {BLUE}; height: 3px; }}
  [data-baseweb="tab-border"] {{ display: none; }}
  /* type */
  h1.hero {{ font-size: 38px; line-height: 1.15; font-weight: 700; color: {INK}; margin: 18px 0 8px 0; }}
  p.lead {{ font-size: 17px; color: #3C4043; margin: 0 0 22px 0; max-width: 760px; line-height: 1.45; }}
  h2.sec {{ font-size: 24px; font-weight: 700; color: {INK}; margin: 8px 0 6px 0; }}
  .label {{ font-size: 12px; font-weight: 700; letter-spacing: 1.2px; color: {BLUE}; text-transform: uppercase; margin: 0 0 6px 0; }}
  /* inputs */
  [data-testid="stFileUploaderDropzone"] {{ background: #FFFFFF; border: 2px dashed {BLUE}; border-radius: 4px; padding: 26px; }}
  [data-testid="stFileUploaderDropzone"] button {{ background: {BLUE}; color: #FFFFFF; border: 0; border-radius: 4px; font-weight: 700; }}
  [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span {{ color: #3C4043; }}
  [data-testid="stFileUploader"] label {{ display: none; }}
  [data-testid="stDownloadButton"] button {{ background: {BLUE}; color: #FFFFFF; border: 0; border-radius: 4px; font-weight: 700; padding: 8px 18px; }}
  /* result */
  .frame img {{ display: block; width: 100%; border: 1px solid {LINE}; border-radius: 4px; }}
  .cap {{ font-size: 14px; color: #3C4043; margin: 8px 0 0 0; line-height: 1.4; }}
  .answer {{ font-size: 52px; font-weight: 700; line-height: 1.05; color: {INK}; margin: 0 0 14px 0; }}
  .badge {{ display: inline-block; color: #FFFFFF; font-size: 15px; font-weight: 700; padding: 6px 12px; border-radius: 4px; margin-right: 10px; }}
  .conf {{ font-size: 15px; color: {INK}; font-weight: 700; }}
  .rule {{ border: 0; border-top: 1px solid {LINE}; margin: 20px 0; }}
  .tip {{ font-size: 17px; line-height: 1.5; color: {INK}; margin: 0; }}
  .note {{ font-size: 15px; color: #3C4043; margin: 12px 0 0 0; }}
  .row {{ display: flex; align-items: center; margin: 0 0 9px 0; font-size: 15px; color: {INK}; }}
  .row .name {{ width: 100px; text-transform: capitalize; }}
  .row .track {{ flex: 1; height: 10px; background: #E8EAED; border-radius: 2px; margin: 0 14px; }}
  .row .fill {{ height: 10px; border-radius: 2px; }}
  .row .pct {{ width: 46px; text-align: right; font-weight: 700; }}
  .foot {{ font-size: 13px; color: #3C4043; margin-top: 16px; }}
  /* tiles */
  .tiles {{ display: flex; gap: 16px; margin: 6px 0 26px 0; }}
  .tile {{ flex: 1; border: 1px solid {LINE}; border-radius: 4px; padding: 18px 20px; background: #FFFFFF; }}
  .tile .big {{ font-size: 40px; font-weight: 700; color: {INK}; line-height: 1.1; }}
  .tile .small {{ font-size: 14px; color: #3C4043; margin-top: 6px; }}
  .tile .goal {{ font-size: 13px; font-weight: 700; margin-top: 8px; }}
  /* tables */
  table.t {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {INK}; }}
  table.t th {{ text-align: left; background: #F1F3F4; font-size: 12px; letter-spacing: 1px; text-transform: uppercase; padding: 10px 12px; border-bottom: 1px solid {LINE}; }}
  table.t td {{ padding: 9px 12px; border-bottom: 1px solid {LINE}; vertical-align: middle; }}
  table.t td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.t img {{ width: 44px; height: 44px; object-fit: cover; border: 1px solid {LINE}; border-radius: 3px; display: block; }}
  .pill {{ display: inline-block; font-size: 12px; font-weight: 700; color: #FFFFFF; padding: 3px 8px; border-radius: 3px; }}
  /* steps */
  .steps {{ display: flex; gap: 14px; margin: 10px 0 24px 0; }}
  .step {{ flex: 1; border: 1px solid {LINE}; border-top: 4px solid {BLUE}; border-radius: 4px; padding: 16px 16px 18px 16px; background: #FFFFFF; }}
  .step .n {{ font-size: 13px; font-weight: 700; color: {BLUE}; letter-spacing: 1px; }}
  .step .h {{ font-size: 19px; font-weight: 700; color: {INK}; margin: 4px 0 8px 0; }}
  .step .b {{ font-size: 14.5px; color: #3C4043; line-height: 1.5; }}
  .box {{ border: 1px solid {LINE}; border-left: 4px solid {AMBER}; border-radius: 4px; padding: 16px 20px; background: #FFFFFF; }}
  .box p {{ margin: 0 0 6px 0; font-size: 15px; color: {INK}; line-height: 1.5; }}
</style>
<div class="topbar"><div class="brand">Eco<span>Sort</span></div>
<div class="meta">ITAI 1378 Computer Vision and AI &nbsp;|&nbsp; Martin Habash</div></div>
""", unsafe_allow_html=True)


# ---------- helpers ----------
@st.cache_resource
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_DIR / "ecosort_mobilenetv2.keras")


def b64(img, size=None, fmt="JPEG", quality=88):
    img = img.convert("RGB")
    if size:
        img = img.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def framed(img, size=None):
    return f'<div class="frame"><img src="data:image/jpeg;base64,{b64(img, size)}"></div>'


def bars(probs, label):
    rows = ""
    for c, p in sorted(zip(CLASSES, probs), key=lambda x: -x[1]):
        color = BLUE if c == label else GRAY
        rows += (f'<div class="row"><div class="name">{html.escape(c)}</div>'
                 f'<div class="track"><div class="fill" style="width:{p*100:.1f}%;background:{color}"></div></div>'
                 f'<div class="pct">{p:.0%}</div></div>')
    return rows


def load_png(name):
    return Image.open(RESULTS_DIR / name)


if "history" not in st.session_state:
    st.session_state.history = []

st.markdown(
    '<h1 class="hero">Which bin does it go in?</h1>'
    '<p class="lead">EcoSort looks at a photo of one waste item, names the material, shows where in the photo it looked, '
    "and gives a sorting tip. Recycling rules differ in every city, so treat the answer as a first guess.</p>",
    unsafe_allow_html=True,
)

tab_one, tab_batch, tab_results, tab_how = st.tabs(["Classify a photo", "Batch of photos", "Model results", "How it works"])

# ---------- tab 1: single photo ----------
with tab_one:
    left, right = st.columns([3, 2], gap="large")
    with left:
        uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key="single")
    with right:
        demo = st.selectbox("No photo? Try a demo item", ["None"] + list(DEMOS), key="demo")
        threshold = st.slider("Say 'Not sure' below this confidence", 0.40, 0.90, float(LOW_CONFIDENCE), 0.05, key="thr")

    image, name = None, ""
    if uploaded:
        image, name = Image.open(uploaded), uploaded.name
    elif demo != "None":
        image, name = Image.open(DEMOS[demo]), DEMOS[demo].name

    if image is not None:
        image = ImageOps.exif_transpose(image).convert("RGB")
        model = load_model()
        t0 = time.perf_counter()
        label, conf, probs = predict_image(model, image)
        seconds = time.perf_counter() - t0

        import gradcam
        cam = gradcam.heatmap(model, image, CLASSES.index(label))
        cam_img = gradcam.overlay(image, cam)

        sure = conf >= threshold
        badge_color, badge_text = (GREEN, "Confident") if sure else (AMBER, "Not sure")
        note = ("" if sure else
                f'<p class="note">The model is under {threshold:.0%} sure. '
                "Try a closer photo with a plain background, or check your city's guide.</p>")

        if not st.session_state.history or st.session_state.history[-1][0] != name or st.session_state.history[-1][1] != label:
            st.session_state.history.append((name, label, conf, sure))

        st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([4, 4, 5], gap="large")
        with c1:
            st.markdown('<div class="label">Your photo</div>' + framed(image, (448, 448)) +
                        '<p class="cap">Resized to 224 x 224 before the model sees it.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="label">Where the model looked</div>' + framed(cam_img) +
                        f'<p class="cap">Heat map (Grad-CAM). Red areas pushed the model toward '
                        f'"{html.escape(label)}". Blue areas hardly mattered.</p>', unsafe_allow_html=True)
        with c3:
            st.markdown(
                f'<div class="label">Result</div>'
                f'<div class="answer">{html.escape(label.capitalize())}</div>'
                f'<span class="badge" style="background:{badge_color}">{badge_text}</span>'
                f'<span class="conf">{conf:.0%} confidence</span>{note}'
                f'<hr class="rule"><div class="label">Where it goes</div>'
                f'<p class="tip">{html.escape(SORTING_TIPS[label])}</p>'
                f'<hr class="rule"><div class="label">All classes</div>{bars(probs, label)}'
                f'<div class="foot">Answer in {seconds:.2f} s &nbsp;|&nbsp; MobileNetV2 trained on TrashNet</div>',
                unsafe_allow_html=True,
            )

        if len(st.session_state.history) > 1:
            rows = "".join(
                f'<tr><td>{html.escape(n)}</td><td style="text-transform:capitalize">{html.escape(l)}</td>'
                f'<td class="num">{c:.0%}</td><td><span class="pill" style="background:{GREEN if s else AMBER}">'
                f'{"Confident" if s else "Not sure"}</span></td></tr>'
                for n, l, c, s in reversed(st.session_state.history[-8:]))
            st.markdown('<hr class="rule"><div class="label">This session</div>'
                        '<table class="t"><tr><th>File</th><th>Prediction</th><th style="text-align:right">Confidence</th>'
                        f'<th>Status</th></tr>{rows}</table>', unsafe_allow_html=True)

# ---------- tab 2: batch ----------
with tab_batch:
    st.markdown('<h2 class="sec">Sort a whole pile at once</h2>'
                '<p class="lead" style="margin-bottom:14px">Upload several photos. EcoSort labels each one, counts them by material, '
                "and lets you download the results as a CSV file.</p>", unsafe_allow_html=True)
    files = st.file_uploader("Photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="batch")
    if files:
        model = load_model()
        out, t0 = [], time.perf_counter()
        for f in files:
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            lab, cf, pr = predict_image(model, im)
            out.append((f.name, lab, cf, cf >= LOW_CONFIDENCE, im))
        total = time.perf_counter() - t0

        counts = {c: sum(1 for o in out if o[1] == c) for c in CLASSES}
        unsure = sum(1 for o in out if not o[3])
        tiles = (f'<div class="tile"><div class="big">{len(out)}</div><div class="small">photos sorted</div></div>'
                 f'<div class="tile"><div class="big">{total:.1f} s</div><div class="small">total time ({total/len(out):.2f} s per photo)</div></div>'
                 f'<div class="tile"><div class="big">{unsure}</div><div class="small">marked "Not sure"</div></div>')
        st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)

        mx = max(counts.values()) or 1
        crow = "".join(
            f'<div class="row"><div class="name">{c}</div><div class="track"><div class="fill" '
            f'style="width:{counts[c]/mx*100:.0f}%;background:{BLUE}"></div></div><div class="pct">{counts[c]}</div></div>'
            for c in CLASSES)
        st.markdown(f'<div class="label">Count by material</div><div style="max-width:620px">{crow}</div>', unsafe_allow_html=True)

        trs = "".join(
            f'<tr><td><img src="data:image/jpeg;base64,{b64(o[4], (88, 88))}"></td><td>{html.escape(o[0])}</td>'
            f'<td style="text-transform:capitalize;font-weight:700">{o[1]}</td><td class="num">{o[2]:.0%}</td>'
            f'<td><span class="pill" style="background:{GREEN if o[3] else AMBER}">{"Confident" if o[3] else "Not sure"}</span></td></tr>'
            for o in out)
        st.markdown('<hr class="rule"><table class="t"><tr><th style="width:60px">Photo</th><th>File</th><th>Prediction</th>'
                    f'<th style="text-align:right">Confidence</th><th>Status</th></tr>{trs}</table>', unsafe_allow_html=True)

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["file", "prediction", "confidence", "status"])
        for o in out:
            w.writerow([o[0], o[1], f"{o[2]:.3f}", "confident" if o[3] else "not sure"])
        st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
        st.download_button("Download results (CSV)", buf.getvalue(), "ecosort_results.csv", "text/csv")

# ---------- tab 3: results ----------
with tab_results:
    metrics = json.loads((RESULTS_DIR / "test_metrics.json").read_text())
    cm = metrics["confusion_matrix"]
    acc, n_test = metrics["test_accuracy"], metrics["n_test"]
    mean_s = metrics["timing"]["mean_seconds"]
    st.markdown('<h2 class="sec">How well does it work?</h2>'
                '<p class="lead" style="margin-bottom:14px">All numbers come from 380 photos the model never saw during training.</p>',
                unsafe_allow_html=True)
    acc_ok = acc >= 0.85
    st.markdown(
        f'<div class="tiles">'
        f'<div class="tile"><div class="big">{acc:.1%}</div><div class="small">accuracy on the test set</div>'
        f'<div class="goal" style="color:{GREEN if acc_ok else RED}">Goal 85%: {"met" if acc_ok else "not met"}</div></div>'
        f'<div class="tile"><div class="big">{mean_s:.3f} s</div><div class="small">model time per photo (CPU only)</div>'
        f'<div class="goal" style="color:{GREEN}">Goal under 2 s: met</div></div>'
        f'<div class="tile"><div class="big">{n_test}</div><div class="small">test photos</div></div>'
        f'<div class="tile"><div class="big">2,527</div><div class="small">photos in TrashNet, 6 classes</div></div></div>',
        unsafe_allow_html=True)

    prow = ""
    for i, c in enumerate(CLASSES):
        tp = cm[i][i]
        sup = sum(cm[i])
        pred = sum(cm[r][i] for r in range(6))
        rec, prec = tp / sup, (tp / pred if pred else 0)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        col = GREEN if rec >= 0.8 else (AMBER if rec >= 0.5 else RED)
        prow += (f'<tr><td style="text-transform:capitalize;font-weight:700">{c}</td><td class="num">{prec:.0%}</td>'
                 f'<td class="num">{rec:.0%}</td><td class="num">{f1:.2f}</td><td class="num">{sup}</td>'
                 f'<td style="width:34%"><div class="track" style="height:10px;background:#E8EAED;border-radius:2px">'
                 f'<div style="height:10px;width:{rec*100:.0f}%;background:{col};border-radius:2px"></div></div></td></tr>')
    st.markdown('<div class="label">Per material</div><table class="t"><tr><th>Class</th><th style="text-align:right">Precision</th>'
                '<th style="text-align:right">Recall</th><th style="text-align:right">F1</th><th style="text-align:right">Test photos</th>'
                f'<th>Recall</th></tr>{prow}</table>', unsafe_allow_html=True)
    st.markdown('<p class="cap" style="margin:10px 0 24px 0">Trash is the weak spot: only 5 of 20 test photos were found. '
                "It is also the smallest class in TrashNet, so the model saw the fewest examples of it.</p>", unsafe_allow_html=True)

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="label">Confusion matrix</div>' + framed(load_png("confusion_matrix.png")) +
                    '<p class="cap">Rows are the true material, columns are the prediction. Most mistakes land on metal.</p>',
                    unsafe_allow_html=True)
    with b:
        st.markdown('<div class="label">Training curves</div>' + framed(load_png("training_curves.png")) +
                    '<p class="cap">Two training runs were compared on the validation set. Run 2 scored 86.0% and was kept.</p>',
                    unsafe_allow_html=True)
    st.markdown('<hr class="rule"><div class="label">Photos it got wrong</div>' + framed(load_png("failure_cases.png")) +
                '<p class="cap">Many errors are shiny or see-through items such as clear plastic and glass, which reflect light '
                "and look alike. This is the failure case explained in the demo.</p>", unsafe_allow_html=True)

# ---------- tab 4: how it works ----------
with tab_how:
    st.markdown('<h2 class="sec">From photo to answer in five steps</h2>', unsafe_allow_html=True)
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="n">STEP 1</div><div class="h">Data</div><div class="b">TrashNet: 2,527 photos in six classes. '
        'Split 70% train, 15% validation, 15% test with a fixed seed, so results can be repeated.</div></div>'
        '<div class="step"><div class="n">STEP 2</div><div class="h">Model</div><div class="b">MobileNetV2 already trained on ImageNet. '
        'We keep what it knows about edges and shapes and add a new six-class output layer (transfer learning).</div></div>'
        '<div class="step"><div class="n">STEP 3</div><div class="h">Training</div><div class="b">Photos are flipped and rotated '
        'a little each round. Two runs were compared on validation accuracy and the better one was kept.</div></div>'
        '<div class="step"><div class="n">STEP 4</div><div class="h">Prediction</div><div class="b">A new photo is resized to 224 x 224. '
        'The model gives a probability for each class. Below the threshold, the app says "Not sure".</div></div>'
        '<div class="step"><div class="n">STEP 5</div><div class="h">Explain</div><div class="b">Grad-CAM paints the parts of the photo '
        'that pushed the answer, so you can check if the model looked at the object or at the background.</div></div></div>',
        unsafe_allow_html=True)
    st.markdown('<div class="label">Limits to know</div>'
                '<div class="box"><p>TrashNet photos have plain backgrounds. Messy real-life photos are harder, and accuracy drops.</p>'
                '<p>Six classes only. Food, batteries, electronics and mixed items are not covered.</p>'
                '<p>The sorting tips are general. Check your own city before you throw something away.</p></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="foot" style="margin-top:22px">Code and notebook: github.com/martinhabash/ecosort-computer-vision</div>',
                unsafe_allow_html=True)
