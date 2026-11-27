"""
Parking Spot Finder
A small Streamlit app that runs a YOLOv8 model on parking lot photos and videos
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
# Styling
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

.stApp, [data-testid="stMarkdownContainer"], label, .stButton button, .stDownloadButton button {
    font-family: 'IBM Plex Sans', sans-serif;
}

.block-container { padding-top: 2.2rem; max-width: 1180px; }
footer { visibility: hidden; }

/* Masthead */
.masthead h1 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    font-size: 3.6rem;
    line-height: 1;
    letter-spacing: -0.01em;
    margin: 0 0 0.5rem 0;
    padding: 0;
    color: #1F2328;
}
.masthead p {
    font-size: 1.08rem;
    color: #4A5058;
    max-width: 38rem;
    margin: 0 0 1.1rem 0;
}
.bay-lines {
    height: 16px;
    margin-bottom: 1.6rem;
    background: repeating-linear-gradient(
        -65deg,
        #F2C230 0px, #F2C230 7px,
        transparent 7px, transparent 30px
    );
    border-top: 3px solid #F2C230;
    border-bottom: 3px solid #F2C230;
}

/* Result numbers */
.stats { display: flex; flex-direction: column; gap: 12px; }
.stat {
    background: #F7F6F2;
    border: 2px solid #1F2328;
    border-radius: 6px;
    padding: 14px 18px 12px 18px;
}
.stat.hero { border-width: 3px; padding-top: 18px; }
.stat-num {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    font-size: 3rem;
    line-height: 1;
}
.stat.hero .stat-num { font-size: 5rem; }
.stat-num.free { color: #1F8A5B; }
.stat-num.taken { color: #C23B22; }
.stat-num.total { color: #1F2328; }
.stat-label { font-size: 0.95rem; color: #4A5058; margin-top: 6px; }

/* Occupancy bar */
.occupancy { margin-top: 4px; }
.occupancy-bar {
    height: 16px;
    background: #1F8A5B;
    border: 2px solid #1F2328;
    border-radius: 3px;
    overflow: hidden;
}
.occupancy-fill { height: 100%; background: #C23B22; }
.occupancy-caption { font-size: 0.9rem; color: #4A5058; margin-top: 6px; }

/* Empty state */
.empty-state {
    border: 2px dashed #9A9A92;
    border-radius: 6px;
    padding: 2.2rem 1.6rem;
    margin-top: 1rem;
    color: #4A5058;
}
.empty-state strong { color: #1F2328; font-size: 1.05rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1.02rem; padding-left: 0; padding-right: 0; }

/* Sidebar */
[data-testid="stSidebar"] { border-right: 2px solid #D2D1CB; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700;
    letter-spacing: 0;
}

@media (max-width: 700px) {
    .masthead h1 { font-size: 2.6rem; }
    .stat.hero .stat-num { font-size: 4rem; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------

def stats_html(stats: utils.Stats) -> str:
    """Result panel: free spots as the big number, then taken, total and an occupancy bar."""
    pct = stats.occupancy
    return (
        '<div class="stats">'
        '<div class="stat hero">'
        f'<div class="stat-num free">{stats.free}</div>'
        '<div class="stat-label">Free spots</div>'
        '</div>'
        '<div class="stat">'
        f'<div class="stat-num taken">{stats.taken}</div>'
        '<div class="stat-label">Taken spots</div>'
        '</div>'
        '<div class="stat">'
        f'<div class="stat-num total">{stats.total}</div>'
        '<div class="stat-label">Spots detected</div>'
        '</div>'
        '<div class="occupancy">'
        f'<div class="occupancy-bar"><div class="occupancy-fill" style="width:{pct:.1f}%"></div></div>'
        f'<div class="occupancy-caption">{pct:.0f}% of the lot is taken</div>'
        '</div>'
        '</div>'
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
    '<h1>Parking Spot Finder</h1>'
    '<p>Upload a photo or a short clip of a parking lot and see how many spots are open. '
    'Works best with an elevated or overhead view.</p>'
    '</div>'
    '<div class="bay-lines"></div>',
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

        left, right = st.columns([3, 1.15], gap="large")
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
            live_left, live_right = st.columns([3, 1.15], gap="large")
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

            player, summary = st.columns([3, 1.15], gap="large")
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
                        '<div class="stat hero">'
                        f'<div class="stat-num free">{avg_free:.0f}</div>'
                        '<div class="stat-label">Free spots on average</div>'
                        '</div>'
                        '<div class="stat">'
                        f'<div class="stat-num total">{min(free_series)} to {max(free_series)}</div>'
                        '<div class="stat-label">Lowest and highest free count</div>'
                        '</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            if len(result["free"]) > 1:
                st.subheader("Free and taken spots over time")
                chart_df = pd.DataFrame(
                    {"Free": result["free"], "Taken": result["taken"]}
                )
                chart_df.index.name = f"Processed frame (every {result['stride']}th)"
                st.line_chart(chart_df, color=["#1F8A5B", "#C23B22"])