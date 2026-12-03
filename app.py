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

INK, MUTED, LINE, BG = "#14211B", "#4C5A52", "#C9CFC7", "#F3F4F0"
BLUE, GREEN, AMBER, RED = "#1D5FD1", "#1E7B4B", "#B86E00", "#B3261E"
BIN = {"cardboard": "#9A6B34", "glass": "#2F7D57", "metal": "#5B6B7A",
       "paper": "#2A62C9", "plastic": "#C9871A", "trash": "#3A3F44"}

# Container deposit per bottle or can, in cents. Only these ten US states have a deposit law.
DEPOSIT = {"California": 5, "Connecticut": 10, "Hawaii": 5, "Iowa": 5, "Maine": 5,
           "Massachusetts": 5, "Michigan": 10, "New York": 5, "Oregon": 10, "Vermont": 5}
HOME = "Texas (no deposit law)"
STATES = [HOME] + sorted(DEPOSIT)
HAS_DEPOSIT = {"glass", "plastic", "metal"}  # bottles and cans

DEMOS = {
    "Plastic container": ROOT / "demo_photos" / "plastic316.jpg",
    "Glass jar": ROOT / "demo_photos" / "glass269.jpg",
    "Trash item": ROOT / "demo_photos" / "trash66.jpg",
}


def cents_for(state):
    return DEPOSIT.get(state, 0)


def money(x):
    return f"${x:,.2f}"


st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Barlow:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
  #MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
  .stApp {{ background: {BG}; }}
  .stApp, .stApp .stMarkdown, .stApp .stMarkdown *, .stApp label, .stApp button, .stApp input, .stApp [data-baseweb="select"] * {{
      font-family: 'Barlow', Arial, Helvetica, sans-serif; color: {INK}; }}
  .block-container {{ max-width: 1240px; padding: 0 2.4rem 3rem 2.4rem; }}
  .mast {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 18px; }}
  .mast .name {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 40px; font-weight: 700; letter-spacing: 0.5px; line-height: 1; }}
  .mast .name b {{ color: {GREEN}; }}
  .mast .who {{ font-size: 15px; color: {MUTED}; }}
  .band {{ width: 100vw; margin-left: calc(50% - 50vw); margin-top: -16px; background-size: cover; background-position: center 35%;
           min-height: 420px; position: relative; display: flex; align-items: flex-end; margin-bottom: 26px; }}
  .band .inner {{ width: 100%; max-width: 1240px; margin: 0 auto; padding: 34px 2.4rem 46px 2.4rem; }}
  .stApp .band .name, .stApp .band .name * {{ color: #FFFFFF !important; }}
  .stApp .band .name {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 30px; font-weight: 700; color: #FFFFFF;
           position: absolute; top: 26px; }}
  .stApp .band h1.hero, .stApp .band h1.hero * {{ color: #FFFFFF !important; }}
  .stApp .band p.lead {{ color: #E4E9E4 !important; margin-bottom: 0; }}
  .stApp .band .photo-credit {{ color: #C9D1CA !important; position: absolute; right: 2.4rem; bottom: 10px; font-size: 12px; color: #C9D1CA; }}
  h1.hero {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 76px; line-height: 0.98; font-weight: 700; margin: 0 0 12px 0; }}
  p.lead {{ font-size: 18px; line-height: 1.45; color: {MUTED}; margin: 0 0 22px 0; max-width: 700px; }}
  h2.sec {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 34px; font-weight: 700; margin: 6px 0 6px 0; }}
  h3.sub {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 24px; font-weight: 600; margin: 0 0 8px 0; }}
  /* tabs */
  [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {LINE}; }}
  button[data-baseweb="tab"] {{ height: 48px; padding: 0; background: transparent; }}
  button[data-baseweb="tab"] p {{ font-size: 19px; font-weight: 600; color: {MUTED}; }}
  button[data-baseweb="tab"][aria-selected="true"] p {{ color: {INK}; }}
  [data-baseweb="tab-highlight"] {{ background: {INK}; height: 3px; }}
  [data-baseweb="tab-border"] {{ display: none; }}
  /* widgets */
  [data-testid="stFileUploaderDropzone"] {{ background: #FFFFFF; border: 2px dashed {INK}; border-radius: 0; padding: 26px; }}
  [data-testid="stFileUploaderDropzone"] button {{ background: {INK}; color: #FFFFFF; border: 0; border-radius: 0; font-weight: 600; }}
  [data-testid="stFileUploaderDropzone"] button * {{ color: #FFFFFF; }}
  [data-testid="stFileUploader"] label {{ display: none; }}
  [data-baseweb="select"] > div {{ border-radius: 0; background: #FFFFFF; border-color: {INK}; }}
  [data-testid="stNumberInput"] input {{ background: #FFFFFF; }}
  [data-testid="stNumberInput"] > div > div {{ border-radius: 0; border-color: {INK}; background: #FFFFFF; }}
  [data-testid="stDownloadButton"] button {{ background: {INK}; border: 0; border-radius: 0; padding: 8px 20px; }}
  [data-testid="stDownloadButton"] button * {{ color: #FFFFFF; font-weight: 600; }}
  [data-testid="stExpander"] {{ border: 0; }}
  [data-testid="stExpander"] details {{ border: 1px solid {LINE}; border-radius: 0; background: transparent; }}
  /* photos */
  .pair {{ display: flex; gap: 18px; }}
  .pair .ph {{ flex: 1; }}
  .pair img {{ display: block; width: 100%; border: 2px solid {INK}; }}
  .cap {{ font-size: 14.5px; color: {MUTED}; margin: 8px 0 0 0; line-height: 1.4; }}
  /* the ticket */
  .ticket {{ position: relative; background: #FFFFFF; padding: 26px 28px 30px 28px; border-top: 8px solid var(--c); margin-bottom: 18px;
            font-family: 'IBM Plex Mono', 'Courier New', monospace; font-size: 14px; color: {INK}; }}
  .stApp .ticket, .stApp .ticket * {{ font-family: 'IBM Plex Mono', 'Courier New', monospace; }}
  .ticket::after {{ content: ""; position: absolute; left: 0; right: 0; bottom: -9px; height: 10px;
      background: linear-gradient(135deg, #FFFFFF 5px, transparent 0) 0 0 / 14px 10px, linear-gradient(225deg, #FFFFFF 5px, transparent 0) 0 0 / 14px 10px; }}
  .ticket .head {{ display: flex; justify-content: space-between; font-size: 13px; color: {MUTED}; }}
  .ticket .dash {{ border-top: 2px dashed {LINE}; margin: 16px 0; }}
  .stApp .ticket .item {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif !important; font-size: 84px; font-weight: 700; line-height: 0.95;
      color: var(--c); text-transform: uppercase; margin: 8px 0 10px 0; }}
  .stApp .ticket .stamp {{ display: inline-block; font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif !important; font-size: 22px; font-weight: 700; letter-spacing: 1.5px;
      text-transform: uppercase; border: 3px solid var(--s); color: var(--s); padding: 1px 12px; transform: rotate(-3deg); margin-right: 14px; }}
  .ticket .ln {{ display: flex; justify-content: space-between; margin: 6px 0; }}
  .ticket .ln.big {{ font-size: 20px; font-weight: 500; }}
  .stApp .ticket .tip, .stApp .ticket .note {{ font-family: 'Barlow', Arial, sans-serif !important; font-size: 16px; line-height: 1.45; margin: 0; }}
  .brow {{ display: flex; align-items: center; margin: 5px 0; }}
  .brow .n {{ width: 92px; text-transform: lowercase; }}
  .brow .t {{ flex: 1; height: 8px; background: #E6E8E2; margin: 0 12px; }}
  .brow .f {{ height: 8px; }}
  .brow .p {{ width: 42px; text-align: right; }}
  .note {{ font-size: 15px; color: {MUTED}; margin: 12px 0 0 0; line-height: 1.4; }}
  /* statement rows */
  .facts {{ display: flex; gap: 0; margin: 6px 0 26px 0; border-top: 1px solid {INK}; border-bottom: 1px solid {INK}; }}
  .fact {{ flex: 1; padding: 16px 22px; border-right: 1px solid {LINE}; }}
  .fact:last-child {{ border-right: 0; }}
  .fact .v {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 54px; font-weight: 700; line-height: 1; }}
  .fact .d {{ font-size: 15px; color: {MUTED}; margin-top: 4px; }}
  .fact .g {{ font-size: 14px; font-weight: 600; margin-top: 6px; }}
  table.t {{ width: 100%; border-collapse: collapse; font-size: 16px; }}
  table.t th {{ text-align: left; font-weight: 600; font-size: 14px; color: {MUTED}; padding: 8px 10px; border-bottom: 2px solid {INK}; }}
  table.t td {{ padding: 9px 10px; border-bottom: 1px solid {LINE}; vertical-align: middle; }}
  table.t td.num, table.t th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.t img {{ width: 46px; height: 46px; object-fit: cover; border: 1px solid {INK}; display: block; }}
  .tag {{ font-weight: 700; color: var(--s); }}
  .pay {{ display: flex; align-items: center; margin: 7px 0; font-size: 16px; }}
  .pay .n {{ width: 150px; }}
  .pay .t {{ flex: 1; height: 14px; background: #E6E8E2; margin: 0 14px; }}
  .pay .f {{ height: 14px; background: {GREEN}; }}
  .pay .v {{ width: 70px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .pay.me .n, .pay.me .v {{ font-weight: 700; }}
  /* how it works */
  .flow {{ margin: 10px 0 24px 0; max-width: 900px; }}
  .flow .s {{ display: flex; gap: 26px; padding: 16px 0; border-bottom: 1px solid {LINE}; }}
  .flow .no {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 54px; font-weight: 700; line-height: 0.9; width: 50px; color: {GREEN}; }}
  .flow .h {{ font-family: 'Barlow Condensed', 'Arial Narrow', Arial, sans-serif; font-size: 27px; font-weight: 700; margin: 0 0 2px 0; }}
  .flow .b {{ font-size: 16.5px; line-height: 1.5; color: {MUTED}; max-width: 700px; }}
  .limits {{ border-left: 5px solid {AMBER}; padding: 4px 0 4px 18px; max-width: 760px; }}
  .limits p {{ margin: 0 0 8px 0; font-size: 16.5px; line-height: 1.45; }}
  .summary {{ font-size: 19px; line-height: 1.5; max-width: 820px; margin: 18px 0 24px 0; }}
  .prose {{ max-width: 760px; }}
  .prose p, .prose li {{ font-size: 17px; line-height: 1.6; margin: 0 0 14px 0; }}
  .prose ul {{ padding-left: 20px; }}
  .credit {{ font-size: 14px; color: {MUTED}; margin-top: 48px; padding-top: 14px; border-top: 1px solid {LINE}; }}
  .credit a {{ color: {MUTED}; }}
  .foot {{ font-size: 14px; color: {MUTED}; margin-top: 18px; }}
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
@st.cache_resource
def load_model():
    from tensorflow import keras
    return keras.models.load_model(MODEL_DIR / "ecosort_mobilenetv2.keras")


def b64(img, size=None, quality=88):
    img = img.convert("RGB")
    if size:
        img = img.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def photo(img, size=None):
    return f'<img src="data:image/jpeg;base64,{b64(img, size)}">'


def bars(probs, label):
    rows = ""
    for c, p in sorted(zip(CLASSES, probs), key=lambda x: -x[1]):
        color = BIN[c] if c == label else "#9AA39C"
        rows += (f'<div class="brow"><div class="n">{c}</div><div class="t"><div class="f" style="width:{p*100:.1f}%;background:{color}"></div></div>'
                 f'<div class="p">{p:.0%}</div></div>')
    return rows


def pay_table(count, label, state):
    """Bars: what `count` items of this kind pay in every deposit state."""
    items = sorted(DEPOSIT.items(), key=lambda kv: (-kv[1], kv[0])) + [("Texas", 0)]
    mx = max(DEPOSIT.values()) * count / 100 or 1
    rows = ""
    for st_name, c in items:
        amt = c * count / 100 if label in HAS_DEPOSIT else 0
        me = " me" if st_name == state.split(" (")[0] else ""
        rows += (f'<div class="pay{me}"><div class="n">{st_name}</div><div class="t"><div class="f" style="width:{amt/mx*100:.0f}%"></div></div>'
                 f'<div class="v">{money(amt)}</div></div>')
    return rows


if "history" not in st.session_state:
    st.session_state.history = []

HERO = base64.b64encode((ROOT / "assets" / "hero.jpg").read_bytes()).decode()
st.markdown(
    f'<div class="band" style="background-image:linear-gradient(rgba(12,20,16,.62),rgba(12,20,16,.78)),url(data:image/jpeg;base64,{HERO})">'
    '<div class="inner"><div class="name">EcoSort</div>'
    '<h1 class="hero">Which bin does it go in?</h1>'
    '<p class="lead">Show EcoSort one item. It names the material, shows what it looked at, and tells you what the same '
    "items would pay back in a state with a bottle deposit.</p></div>"
    '<div class="photo-credit">Photo: crushed can bales at the Greenville, NC recycling sorting facility (public domain)</div></div>',
    unsafe_allow_html=True)

tab_one, tab_batch, tab_results, tab_how = st.tabs(["Classify a photo", "Batch of photos", "Model results", "How it works"])

# ---------- tab 1 ----------
with tab_one:
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    top_l, top_r = st.columns([5, 4], gap="large")
    with top_l:
        uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key="single")
    with top_r:
        demo = st.selectbox("No photo? Try a demo item", ["None"] + list(DEMOS), key="demo")
        s1, s2 = st.columns([3, 2])
        state = s1.selectbox("Where do you live?", STATES, key="state1")
        count = s2.number_input("How many like it?", 1, 500, 10, key="count1")
        with st.expander("Settings"):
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
        cam_img = gradcam.overlay(image, gradcam.heatmap(model, image, CLASSES.index(label)))

        sure = conf >= threshold
        stamp_c, stamp_t = (GREEN, "Confident") if sure else (AMBER, "Not sure")
        note = ("" if sure else
                f'<p class="note">Under {threshold:.0%} sure. Try a closer photo on a plain background, or check your city guide.</p>')

        per = cents_for(state)
        eligible = label in HAS_DEPOSIT
        total = per * count / 100 if eligible else 0
        if eligible and per:
            cash = (f'<div class="ln"><span>Deposit in {html.escape(state)}</span><span>{per} cents each</span></div>'
                    f'<div class="ln"><span>Items</span><span>x {count}</span></div>'
                    f'<div class="ln big"><span>You get back</span><span>{money(total)}</span></div>')
        elif eligible:
            best = max(DEPOSIT.values()) * count / 100
            cash = (f'<div class="ln"><span>Deposit where you live</span><span>none</span></div>'
                    f'<div class="ln big"><span>You get back</span><span>$0.00</span></div>'
                    f'<p class="note" style="margin-top:8px">The same {count} items return up to {money(best)} in Michigan or Oregon.</p>')
        else:
            cash = (f'<div class="ln big"><span>You get back</span><span>$0.00</span></div>'
                    f'<p class="note" style="margin-top:8px">{html.escape(label.capitalize())} has no bottle deposit anywhere in the US.</p>')

        if not st.session_state.history or st.session_state.history[-1][:2] != (name, label):
            st.session_state.history.append((name, label, conf, sure))

        st.markdown('<div style="height:26px"></div>', unsafe_allow_html=True)
        left, right = st.columns([7, 5], gap="large")
        with left:
            st.markdown(
                f'<div class="pair"><div class="ph">{photo(image, (560, 560))}<p class="cap">Your photo, squared to 224 x 224 for the model.</p></div>'
                f'<div class="ph">{photo(cam_img)}<p class="cap">Where it looked (Grad-CAM). Red pushed the answer toward {html.escape(label)}, blue hardly mattered.</p></div></div>',
                unsafe_allow_html=True)
            st.markdown('<div style="height:10px"></div><h3 class="sub">What these items pay in each state</h3>'
                        f'<p class="cap" style="margin:0 0 10px 0">{count} items of this kind. Only bottles and cans carry a deposit, '
                        'and only ten states have the law. Amounts come from the state deposit laws; check the current rate before you count on it.</p>'
                        f'<div style="max-width:760px">{pay_table(count, label, state)}</div>', unsafe_allow_html=True)


        with right:
            st.markdown(
                f'<div class="ticket" style="--c:{BIN[label]};--s:{stamp_c}">'
                f'<div class="head"><span>EcoSort</span><span>{html.escape(name[:18])}</span></div>'
                f'<div class="item">{html.escape(label)}</div>'
                f'<span class="stamp">{stamp_t}</span><span>{conf:.0%} sure</span>{note}'
                f'<div class="dash"></div>{bars(probs, label)}'
                f'<div class="dash"></div><p class="tip">{html.escape(SORTING_TIPS[label])}</p>'
                f'<div class="dash"></div>{cash}'
                f'<div class="dash"></div><div class="head"><span>Answer in {seconds:.2f} s</span><span>MobileNetV2</span></div></div>',
                unsafe_allow_html=True)

        if len(st.session_state.history) > 1:
            rows = "".join(
                f'<tr><td>{html.escape(n)}</td><td style="text-transform:capitalize">{l}</td><td class="num">{c:.0%}</td>'
                f'<td><span class="tag" style="--s:{GREEN if s else AMBER}">{"Confident" if s else "Not sure"}</span></td></tr>'
                for n, l, c, s in reversed(st.session_state.history[-8:]))
            st.markdown('<div style="height:22px"></div><h3 class="sub">This session</h3>'
                        '<table class="t"><tr><th>File</th><th>Material</th><th class="num">Confidence</th><th>Status</th></tr>'
                        f'{rows}</table>', unsafe_allow_html=True)

# ---------- tab 2 ----------
with tab_batch:
    st.markdown('<h2 class="sec">Sort a whole pile at once</h2>'
                '<p class="lead" style="margin-bottom:14px">Upload several photos. EcoSort labels each one, counts them, '
                "adds up the deposit refund, and gives you a CSV file.</p>", unsafe_allow_html=True)
    bl, br = st.columns([3, 1], gap="large")
    files = bl.file_uploader("Photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="batch")
    bstate = br.selectbox("Where do you live?", STATES, key="state2")
    if files:
        model = load_model()
        out, t0 = [], time.perf_counter()
        for f in files:
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            lab, cf, _ = predict_image(model, im)
            out.append((f.name, lab, cf, cf >= LOW_CONFIDENCE, im))
        total_t = time.perf_counter() - t0
        n_dep = sum(1 for o in out if o[1] in HAS_DEPOSIT)
        refund = n_dep * cents_for(bstate) / 100
        unsure = sum(1 for o in out if not o[3])
        where = "in " + bstate if cents_for(bstate) else "where you live (no deposit law)"
        best = n_dep * max(DEPOSIT.values()) / 100
        if cents_for(bstate):
            money_line = f"In {html.escape(bstate)} that is {money(refund)} back at the store."
        else:
            money_line = f"{html.escape(bstate.split(' (')[0])} has no deposit law, so there is no refund. In Michigan or Oregon the same items would pay {money(best)}."
        st.markdown(
            f'<p class="summary">Sorted {len(out)} photos in {total_t:.1f} seconds. {n_dep} of them are bottles or cans. {money_line}'
            + (f' {unsure} photo{"s" if unsure != 1 else ""} came back "Not sure", so look at those again.' if unsure else "")
            + '</p>', unsafe_allow_html=True)

        counts = {c: sum(1 for o in out if o[1] == c) for c in CLASSES}
        mx = max(counts.values()) or 1
        crow = "".join(
            f'<div class="pay"><div class="n" style="text-transform:capitalize">{c}</div><div class="t"><div class="f" '
            f'style="width:{counts[c]/mx*100:.0f}%;background:{BIN[c]}"></div></div><div class="v">{counts[c]}</div></div>' for c in CLASSES)
        st.markdown(f'<h3 class="sub">Count by material</h3><div style="max-width:680px">{crow}</div>', unsafe_allow_html=True)

        trs = "".join(
            f'<tr><td><img src="data:image/jpeg;base64,{b64(o[4], (92, 92))}"></td><td>{html.escape(o[0])}</td>'
            f'<td style="text-transform:capitalize;font-weight:700;color:{BIN[o[1]]}">{o[1]}</td><td class="num">{o[2]:.0%}</td>'
            f'<td><span class="tag" style="--s:{GREEN if o[3] else AMBER}">{"Confident" if o[3] else "Not sure"}</span></td></tr>' for o in out)
        st.markdown('<div style="height:20px"></div><table class="t"><tr><th style="width:64px">Photo</th><th>File</th><th>Material</th>'
                    f'<th class="num">Confidence</th><th>Status</th></tr>{trs}</table>', unsafe_allow_html=True)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["file", "prediction", "confidence", "status"])
        for o in out:
            w.writerow([o[0], o[1], f"{o[2]:.3f}", "confident" if o[3] else "not sure"])
        st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
        st.download_button("Download results (CSV)", buf.getvalue(), "ecosort_results.csv", "text/csv")

# ---------- tab 3 ----------
with tab_results:
    metrics = json.loads((RESULTS_DIR / "test_metrics.json").read_text())
    cm, acc, n_test = metrics["confusion_matrix"], metrics["test_accuracy"], metrics["n_test"]
    mean_s = metrics["timing"]["mean_seconds"]
    st.markdown(
        '<h2 class="sec">How accurate is it?</h2>'
        f'<p class="lead" style="margin-bottom:16px">I kept {n_test} photos out of training and only used them at the end. '
        f'The model got {acc:.1%} of them right.</p>'
        '<table class="t" style="max-width:820px"><tr><th>Goal from my proposal</th><th>Target</th><th>Result</th><th>Met?</th></tr>'
        f'<tr><td>Accuracy on the test photos</td><td>85%</td><td>{acc:.1%}</td><td style="color:{RED};font-weight:600">No, 1.8 points short</td></tr>'
        f'<tr><td>Time to classify one photo</td><td>under 2 s</td><td>{mean_s:.3f} s on a CPU</td><td style="color:{GREEN};font-weight:600">Yes</td></tr>'
        '</table><div style="height:30px"></div>', unsafe_allow_html=True)

    prow = ""
    for i, c in enumerate(CLASSES):
        tp, sup = cm[i][i], sum(cm[i])
        pred = sum(cm[r][i] for r in range(6))
        rec, prec = tp / sup, (tp / pred if pred else 0)
        prow += (f'<tr><td style="text-transform:capitalize">{c}</td><td class="num">{sup}</td><td class="num">{tp}</td>'
                 f'<td class="num">{rec:.0%}</td><td class="num">{prec:.0%}</td></tr>')
    st.markdown('<h3 class="sub">By material</h3><table class="t" style="max-width:820px"><tr><th>Material</th><th class="num">Test photos</th>'
                f'<th class="num">Found</th><th class="num">Recall</th><th class="num">Precision</th></tr>{prow}</table>'
                '<p class="cap" style="margin:10px 0 30px 0;max-width:820px">Trash is the weak one. The model found only 5 of the 20 trash photos. '
                "Trash is also the smallest folder in TrashNet, so it had the fewest examples to learn from.</p>", unsafe_allow_html=True)
    a, b = st.columns(2, gap="large")
    a.markdown('<h3 class="sub">Confusion matrix</h3><div class="pair"><div class="ph">' + photo(Image.open(RESULTS_DIR / "confusion_matrix.png")) +
               '</div></div><p class="cap">Rows are the real material and columns are what the model said. Most mistakes end up in the metal column.</p>', unsafe_allow_html=True)
    b.markdown('<h3 class="sub">Training curves</h3><div class="pair"><div class="ph">' + photo(Image.open(RESULTS_DIR / "training_curves.png")) +
               '</div></div><p class="cap">I trained it twice. Run 2 reached 86.0% on the validation photos, so I kept that one.</p>', unsafe_allow_html=True)
    st.markdown('<div style="height:20px"></div><h3 class="sub">Photos it got wrong</h3><div class="pair"><div class="ph">' +
                photo(Image.open(RESULTS_DIR / "failure_cases.png")) + '</div></div>'
                '<p class="cap">A lot of the misses are shiny or clear items, like plastic boxes and glass jars. They reflect light and look alike in a photo.</p>',
                unsafe_allow_html=True)

# ---------- tab 4 ----------
with tab_how:
    st.markdown('''
<div class="prose">
<h2 class="sec">How it works</h2>
<p>I trained the model on TrashNet, a public set of 2,527 photos of single items on a plain background. The photos are split into six
folders: cardboard, glass, metal, paper, plastic and trash. I split them 70/15/15 into training, validation and test with a fixed seed,
so the split is the same every time the code runs.</p>
<p>Training a network from zero needs far more photos than that, so I started from MobileNetV2, which was already trained on ImageNet.
It already knows edges, shapes and textures. I replaced its last layer with a new one for my six classes and trained that part first,
then unfroze the top of the network and trained a little more. During training each photo gets a random flip and a small rotation, so the
model doesn't just memorize the exact pictures.</p>
<p>When you upload a photo, the app resizes it to 224 by 224 pixels and the model gives a score for each class. The highest score is the
answer. If that score is under 60% (you can change this under Settings), the app says Not sure instead of pretending.</p>
<p>The heat map uses Grad-CAM. It looks at the last layer of the network and shows which parts of the photo raised the score for the
answer. I added it to check if the model looks at the item or at the background.</p>
<p>The cash back number is simple math. Glass, plastic and metal usually mean a bottle or can, so I multiply the number of items by the
deposit in the state you pick. Ten states have a deposit law. Texas, where I live, doesn't, so in Houston the refund is zero.</p>
<h3 class="sub" style="margin-top:28px">What it can't do</h3>
<ul>
<li>Real photos with a messy background are harder than TrashNet photos, so expect lower accuracy at home.</li>
<li>It only knows six materials. Food, batteries and electronics are not in the data.</li>
<li>Not every bottle or can has a deposit, and the amounts can change. Check your state before you count on the money.</li>
<li>The sorting tips are general. Your city may have different rules.</li>
</ul>
</div>''', unsafe_allow_html=True)

st.markdown('<p class="credit">Made by Martin Habash for ITAI 1378, Computer Vision and AI. '
            'Code: <a href="https://github.com/martinhabash/ecosort-computer-vision">github.com/martinhabash/ecosort-computer-vision</a></p>',
            unsafe_allow_html=True)
