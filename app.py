"""
Parking Spot Finder
A Streamlit app that runs a YOLOv8 model on parking lot photos and videos
and tells you how many spots are free.

Run locally with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import utils

DEFAULT_WEIGHTS = os.environ.get("MODEL_PATH", "models/best.pt")

st.set_page_config(
    page_title="Parking Spot Finder",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling (dark theme)
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg: #0B0E13;
    --surface: #121721;
    --surface-2: #171E2B;
    --line: #232B3A;
    --text: #E8ECF3;
    --muted: #8B95A7;
    --free: #3DF5A7;
    --taken: #FF5C5C;
    --amber: #FFC62E;
}

/* Base */
.stApp {
    background:
        radial-gradient(1100px 500px at 85% -10%, rgba(61,245,167,0.07), transparent 60%),
        radial-gradient(900px 500px at -10% 0%, rgba(255,198,46,0.05), transparent 55%),
        var(--bg);
    color: var(--text);
}
.stApp, [data-testid="stMarkdownContainer"], label, .stButton button, .stDownloadButton button {
    font-family: 'IBM Plex Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.4rem; max-width: 1220px; }
footer { visibility: hidden; }
hr { border-color: var(--line); }

/* Masthead */
.masthead h1 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    font-size: 4.4rem;
    line-height: 0.95;
    letter-spacing: -0.01em;
    margin: 0 0 0.7rem 0;
    padding: 0;
    color: var(--text);
}
.masthead h1 .hl {
    color: var(--free);
    text-shadow: 0 0 32px rgba(61,245,167,0.45);
}
.masthead p {
    font-size: 1.08rem;
    color: var(--muted);
    max-width: 40rem;
    margin: 0 0 1.6rem 0;
}

/* The row of bays under the title */
.lot {
    display: flex;
    height: 74px;
    padding: 0 6px;
    margin-bottom: 2rem;
    border-bottom: 2px solid rgba(255,198,46,0.55);
    background: linear-gradient(180deg, transparent 0%, rgba(255,198,46,0.04) 100%);
}
.bay {
    flex: 1;
    position: relative;
    border-left: 2px solid rgba(255,198,46,0.75);
    display: flex;
    align-items: center;
    justify-content: center;
}
.bay:last-child { border-right: 2px solid rgba(255,198,46,0.75); }
.bay .car {
    width: 58%;
    height: 78%;
    border-radius: 9px 9px 6px 6px;
    background: linear-gradient(180deg, #2A3344 0%, #1B2230 100%);
    border: 1px solid #2F394C;
    position: relative;
}
.bay .car::before, .bay .car::after {
    content: "";
    position: absolute;
    bottom: 7px;
    width: 7px;
    height: 4px;
    border-radius: 2px;
    background: var(--taken);
    box-shadow: 0 0 8px rgba(255,92,92,0.8);
}
.bay .car::before { left: 6px; }
.bay .car::after { right: 6px; }
.bay.free span {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    font-size: 1.6rem;
    color: var(--free);
    text-shadow: 0 0 14px rgba(61,245,167,0.9);
    animation: pulse 2.6s ease-in-out infinite;
}
.bay.free::after {
    content: "";
    position: absolute;
    inset: 10px 8px;
    border: 1.5px dashed rgba(61,245,167,0.45);
    border-radius: 8px;
    animation: pulse 2.6s ease-in-out infinite;
    animation-delay: inherit;
}
@keyframes pulse {
    0%, 100% { opacity: 0.45; }
    50% { opacity: 1; }
}
@media (prefers-reduced-motion: reduce) {
    .bay.free span, .bay.free::after { animation: none; }
}

/* Result cards */
.stats { display: flex; flex-direction: column; gap: 12px; }
.stat {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px 20px 14px 20px;
}
.stat.hero {
    background: linear-gradient(155deg, #0F2A21 0%, var(--surface) 75%);
    border-color: #1D5C45;
    box-shadow: 0 0 0 1px rgba(61,245,167,0.08), 0 14px 40px -18px rgba(61,245,167,0.35);
    padding-top: 20px;
}
.stat-num {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 2.3rem;
    line-height: 1;
}
.stat.hero .stat-num { font-size: 4.6rem; }
.stat-num.free { color: var(--free); text-shadow: 0 0 26px rgba(61,245,167,0.4); }
.stat-num.taken { color: var(--taken); }
.stat-num.total { color: var(--text); }
.stat-label { font-size: 0.92rem; color: var(--muted); margin-top: 8px; }

/* Occupancy ring */
.ring-card {
    display: flex;
    align-items: center;
    gap: 18px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px 20px;
}
.ring {
    --p: 0;
    width: 92px;
    height: 92px;
    flex: none;
    border-radius: 50%;
    background: conic-gradient(var(--taken) calc(var(--p) * 1%), var(--free) 0);
    display: grid;
    place-items: center;
}
.ring-hole {
    width: 68px;
    height: 68px;
    border-radius: 50%;
    background: var(--surface);
    display: grid;
    place-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--text);
}
.ring-text { font-size: 0.92rem; color: var(--muted); line-height: 1.45; }
.ring-text b { color: var(--text); font-weight: 600; }

/* Status pill in the sidebar */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 7px 13px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    border-radius: 999px;
    font-size: 0.86rem;
    color: var(--text);
    margin-bottom: 0.9rem;
}
.pill .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--free);
    box-shadow: 0 0 10px var(--free);
}
.pill .names { color: var(--muted); font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }

/* Empty state */
.empty-state {
    border: 1.5px dashed rgba(255,198,46,0.4);
    background: var(--surface);
    border-radius: 14px;
    padding: 2.2rem 1.8rem;
    margin-top: 1rem;
    color: var(--muted);
}
.empty-state strong { color: var(--text); font-size: 1.08rem; }

/* Widgets */
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface);
    border: 1.5px dashed rgba(255,198,46,0.45);
    border-radius: 14px;
    transition: border-color .2s, box-shadow .2s;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--amber);
    box-shadow: 0 0 0 4px rgba(255,198,46,0.08);
}
[data-testid="stImage"] img, [data-testid="stVideo"] video {
    border-radius: 14px;
    border: 1px solid var(--line);
    box-shadow: 0 24px 60px -30px rgba(0,0,0,0.9);
}
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
}
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    letter-spacing: 0.01em;
}

/* Buttons */
button[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {
    background: var(--amber);
    color: #0B0E13;
    border: none;
    font-weight: 600;
    border-radius: 10px;
    transition: box-shadow .2s, transform .1s;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton button[kind="primary"]:hover {
    background: var(--amber);
    color: #0B0E13;
    box-shadow: 0 0 0 4px rgba(255,198,46,0.18), 0 10px 30px -10px rgba(255,198,46,0.6);
}
button[data-testid="stBaseButton-secondary"], .stDownloadButton button {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 10px;
}
button[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton button:hover {
    border-color: var(--amber);
    color: var(--amber);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    font-size: 1.02rem;
    padding-left: 0;
    padding-right: 0;
    color: var(--muted);
}
.stTabs [aria-selected="true"] { color: var(--text); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--amber); height: 3px; }

@media (max-width: 700px) {
    .masthead h1 { font-size: 3rem; }
    .stat.hero .stat-num { font-size: 3.8rem; }
    .lot { height: 56px; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------

# O = occupied bay, F = free bay. Purely decorative.
LOT_PATTERN = "OOFOOOFOFOOO"


def lot_html() -> str:
    bays = []
    for i, ch in enumerate(LOT_PATTERN):
        if ch == "O":
            bays.append('<div class="bay"><div class="car"></div></div>')
        else:
            delay = f"{(i % 4) * 0.5:.1f}s"
            bays.append(f'<div class="bay free" style="animation-delay:{delay}"><span>P</span></div>')
    return '<div class="lot">' + "".join(bays) + "</div>"


def stat_card(value, label: str, kind: str = "total", hero: bool = False) -> str:
    cls = "stat hero" if hero else "stat"
    return (
        f'<div class="{cls}">'
        f'<div class="stat-num {kind}">{value}</div>'
        f'<div class="stat-label">{label}</div>'
        "</div>"
    )


def stats_html(stats: utils.Stats) -> str:
    """Free spots as the big number, then taken, total and an occupancy ring."""
    pct = stats.occupancy
    ring = (
        '<div class="ring-card">'
        f'<div class="ring" style="--p:{pct:.1f}"><div class="ring-hole">{pct:.0f}%</div></div>'
        f'<div class="ring-text"><b>{stats.taken}</b> of <b>{stats.total}</b> spots are taken</div>'
        "</div>"
    )
    return (
        '<div class="stats">'
        + stat_card(stats.free, "Free spots", "free", hero=True)
        + stat_card(stats.taken, "Taken spots", "taken")
        + stat_card(stats.total, "Spots detected", "total")
        + ring
        + "</div>"
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><br>{body}</div>',
        unsafe_allow_html=True,
    )


def save_upload(uploaded, suffix: str) -> str:
    """Write an uploaded file to a temp path and return it."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return tmp.name


@st.cache_resource(show_spinner="Loading model...")
def get_model(weights_path: str):
    return utils.load_model(weights_path)


# --------------------------------------------------------------------------
# Masthead
# --------------------------------------------------------------------------

st.markdown(
    '<div class="masthead">'
    '<h1>Parking <span class="hl">Spot</span> Finder</h1>'
    "<p>Upload a photo or a short clip of a parking lot and see how many spots are open. "
    "Works best with an elevated or overhead view.</p>"
    "</div>" + lot_html(),
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")

    st.subheader("Model")
    custom_weights = st.file_uploader("Use your own weights (.pt)", type=["pt"])

    if custom_weights is not None:
        digest = hashlib.md5(custom_weights.getbuffer()).hexdigest()[:12]
        weights_path = Path(tempfile.gettempdir()) / f"weights_{digest}.pt"
        if not weights_path.exists():
            weights_path.write_bytes(custom_weights.getbuffer())
    else:
        weights_path = Path(DEFAULT_WEIGHTS)

    if not weights_path.exists():
        st.error(
            f"No weights found at `{weights_path}`. Put your trained `best.pt` "
            "in the models folder or upload one above."
        )
        st.stop()

    model = get_model(str(weights_path))
    names = utils.class_names(model)

    st.markdown(
        f'<div class="pill"><span class="dot"></span>Model ready'
        f'<span class="names">{" / ".join(names)}</span></div>',
        unsafe_allow_html=True,
    )

    expected = set(utils.FREE_CLASSES) | set(utils.TAKEN_CLASSES)
    if not expected.issubset(names):
        st.warning(
            f"These weights have the classes {names}, but the app expects "
            f"{sorted(expected)}. Counts may be wrong."
        )

    # 'empty' is a free spot, 'occupied' is a taken one.
    free_classes = list(utils.FREE_CLASSES)

    st.subheader("Detection")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Raise it to drop weak detections, lower it to catch more spots.")
    iou = st.slider("Overlap threshold (IoU)", 0.1, 0.9, 0.5, 0.05,
                    help="Boxes that overlap more than this are merged into one.")
    imgsz = st.select_slider("Image size", options=[320, 480, 640, 800, 960], value=640,
                             help="The model was trained at 640. Larger sizes are slower.")

    st.subheader("Display")
    show_labels = st.toggle("Show labels on boxes", value=True)
    show_conf = st.toggle("Show confidence scores", value=False)


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

tab_image, tab_video = st.tabs(["Photo", "Video"])

# ---- Photo -----------------------------------------------------------------

with tab_image:
    image_file = st.file_uploader(
        "Parking lot photo", type=["jpg", "jpeg", "png"], key="image_upload"
    )

    if image_file is None:
        empty_state(
            "No photo yet",
            "Drop a JPG or PNG above. A shot from a rooftop or a high window gives the cleanest result.",
        )
    else:
        pil_image = Image.open(image_file).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        with st.spinner("Counting spots..."):
            detections = utils.run_detection(model, image_bgr, free_classes, conf, iou, imgsz)

        annotated = utils.draw_detections(image_bgr, detections, show_labels, show_conf)
        stats = utils.summarize(detections)

        left, right = st.columns([3, 1.2], gap="large")
        with left:
            st.image(utils.bgr_to_rgb(annotated), use_container_width=True)
        with right:
            st.markdown(stats_html(stats), unsafe_allow_html=True)
            st.write("")
            st.download_button(
                "Download annotated photo",
                data=utils.image_to_png_bytes(annotated),
                file_name=f"{Path(image_file.name).stem}_detected.png",
                mime="image/png",
                use_container_width=True,
            )

        if not detections:
            st.info("Nothing detected. Try lowering the confidence threshold in the sidebar.")
        else:
            with st.expander("See every detection"):
                st.dataframe(utils.detections_to_df(detections), use_container_width=True)


# ---- Video -----------------------------------------------------------------

with tab_video:
    video_file = st.file_uploader(
        "Parking lot clip", type=["mp4", "mov", "avi", "mkv"], key="video_upload"
    )

    if video_file is None:
        empty_state(
            "No clip yet",
            "Drop a short video above. Shorter clips finish faster, since every processed frame goes through the model.",
        )
    else:
        col_a, col_b = st.columns([1, 1], gap="large")
        with col_a:
            frame_stride = st.select_slider(
                "Process every Nth frame",
                options=[1, 2, 3, 5, 10],
                value=3,
                help="Skipping frames makes processing much faster. Parked cars barely move, so 3 or 5 is usually fine.",
            )
        with col_b:
            st.write("")
            run_video = st.button("Run detection", type="primary", use_container_width=True)

        if run_video:
            input_path = save_upload(video_file, Path(video_file.name).suffix or ".mp4")
            output_path = str(Path(input_path).with_name(Path(input_path).stem + "_out.mp4"))

            progress_bar = st.progress(0.0, text="Starting...")
            live_left, live_right = st.columns([3, 1.2], gap="large")
            frame_slot = live_left.empty()
            stats_slot = live_right.empty()

            def on_preview(frame_bgr: np.ndarray, frame_stats: utils.Stats, progress: float) -> None:
                frame_slot.image(utils.bgr_to_rgb(frame_bgr), use_container_width=True)
                stats_slot.markdown(stats_html(frame_stats), unsafe_allow_html=True)
                progress_bar.progress(progress, text=f"Processing... {progress * 100:.0f}%")

            try:
                history = utils.process_video(
                    model,
                    input_path,
                    output_path,
                    free_classes=free_classes,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    frame_stride=frame_stride,
                    show_labels=show_labels,
                    show_conf=show_conf,
                    on_preview=on_preview,
                )
            except ValueError as err:
                progress_bar.empty()
                st.error(str(err))
                st.stop()

            progress_bar.progress(1.0, text="Finishing up the video file...")
            final_path = utils.make_browser_playable(output_path)

            st.session_state["video_result"] = {
                "source_name": video_file.name,
                "video_bytes": Path(final_path).read_bytes(),
                "free": [s.free for s in history],
                "taken": [s.taken for s in history],
                "stride": frame_stride,
            }

            progress_bar.empty()
            frame_slot.empty()
            stats_slot.empty()

        result = st.session_state.get("video_result")
        if result and result["source_name"] == video_file.name:
            st.success("Done. Here is the annotated video.")

            player, summary = st.columns([3, 1.2], gap="large")
            with player:
                st.video(result["video_bytes"])
                st.download_button(
                    "Download annotated video",
                    data=result["video_bytes"],
                    file_name=f"{Path(result['source_name']).stem}_detected.mp4",
                    mime="video/mp4",
                )
            with summary:
                free_series = result["free"]
                if free_series:
                    avg_free = sum(free_series) / len(free_series)
                    st.markdown(
                        '<div class="stats">'
                        + stat_card(f"{avg_free:.0f}", "Free spots on average", "free", hero=True)
                        + stat_card(f"{min(free_series)} to {max(free_series)}",
                                    "Lowest and highest free count", "total")
                        + "</div>",
                        unsafe_allow_html=True,
                    )

            if len(result["free"]) > 1:
                st.subheader("Free and taken spots over time")
                chart_df = pd.DataFrame({"Free": result["free"], "Taken": result["taken"]})
                chart_df.index.name = f"Processed frame (every {result['stride']}th)"
                st.line_chart(chart_df, color=["#3DF5A7", "#FF5C5C"])