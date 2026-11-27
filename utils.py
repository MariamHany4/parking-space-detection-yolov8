"""
Helpers for the parking spot detector.

Everything that touches the model, OpenCV or the filesystem lives here so
app.py can stay focused on layout.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# The model was trained with exactly two classes: ['empty', 'occupied'].
FREE_CLASSES = ("empty",)
TAKEN_CLASSES = ("occupied",)

# Colours are defined in RGB because that is what the web UI uses,
# and flipped to BGR only at the moment we draw with OpenCV.
FREE_RGB = (31, 138, 91)
TAKEN_RGB = (194, 59, 34)

FREE_BGR = FREE_RGB[::-1]
TAKEN_BGR = TAKEN_RGB[::-1]


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    label: str
    confidence: float
    is_free: bool


@dataclass
class Stats:
    free: int
    taken: int

    @property
    def total(self) -> int:
        return self.free + self.taken

    @property
    def occupancy(self) -> float:
        """Share of spots that are taken, from 0 to 100."""
        return (self.taken / self.total * 100) if self.total else 0.0


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def load_model(weights_path: str | Path) -> YOLO:
    """Load YOLO weights from disk."""
    return YOLO(str(weights_path))


def class_names(model: YOLO) -> list[str]:
    """Return the model's class names as a plain list, ordered by class id."""
    names = model.names
    if isinstance(names, dict):
        return [names[k] for k in sorted(names)]
    return list(names)


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------

def run_detection(
    model: YOLO,
    image_bgr: np.ndarray,
    free_classes: Iterable[str] = FREE_CLASSES,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
) -> list[Detection]:
    """Run the model on one BGR image and return a clean list of detections."""
    free_set = set(free_classes)
    result = model.predict(
        source=image_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )[0]

    names = result.names
    detections: list[Detection] = []

    if result.boxes is None or len(result.boxes) == 0:
        return detections

    xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)

    for box, score, cls_id in zip(xyxy, scores, classes):
        label = str(names[int(cls_id)])
        detections.append(
            Detection(
                box=tuple(float(v) for v in box),
                label=label,
                confidence=float(score),
                is_free=label in free_set,
            )
        )
    return detections


def summarize(detections: list[Detection]) -> Stats:
    free = sum(1 for d in detections if d.is_free)
    return Stats(free=free, taken=len(detections) - free)


def detections_to_df(detections: list[Detection]) -> pd.DataFrame:
    rows = [
        {
            "status": "free" if d.is_free else "taken",
            "class": d.label,
            "confidence": round(d.confidence, 3),
            "x1": int(d.box[0]),
            "y1": int(d.box[1]),
            "x2": int(d.box[2]),
            "y2": int(d.box[3]),
        }
        for d in detections
    ]
    return pd.DataFrame(rows, columns=["status", "class", "confidence", "x1", "y1", "x2", "y2"])


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Detection],
    show_labels: bool = True,
    show_conf: bool = False,
    fill_alpha: float = 0.20,
) -> np.ndarray:
    """Draw tinted boxes on a copy of the image. Free spots are green, taken are red."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    longest = max(h, w)

    thickness = max(2, round(longest / 600))
    font_scale = max(0.45, longest / 1800)
    text_thickness = max(1, round(font_scale * 2))

    # Soft fill first, so the outlines stay crisp on top.
    overlay = out.copy()
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = FREE_BGR if d.is_free else TAKEN_BGR
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    out = cv2.addWeighted(overlay, fill_alpha, out, 1 - fill_alpha, 0)

    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = FREE_BGR if d.is_free else TAKEN_BGR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        if not show_labels:
            continue

        text = d.label
        if show_conf:
            text = f"{d.label} {d.confidence:.2f}"

        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        pad = 4
        # Put the tag above the box, or inside it when there is no room above.
        tag_top = y1 - th - baseline - pad * 2
        if tag_top < 0:
            tag_top = y1
        tag_bottom = tag_top + th + baseline + pad * 2
        tag_right = min(x1 + tw + pad * 2, w)

        cv2.rectangle(out, (x1, tag_top), (tag_right, tag_bottom), color, -1)
        cv2.putText(
            out,
            text,
            (x1 + pad, tag_bottom - baseline - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
    return out


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def image_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Could not encode the image as PNG.")
    return buf.tobytes()


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------

def process_video(
    model: YOLO,
    input_path: str | Path,
    output_path: str | Path,
    free_classes: Iterable[str],
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    frame_stride: int = 2,
    show_labels: bool = False,
    show_conf: bool = False,
    preview_every: int = 3,
    on_preview: Callable[[np.ndarray, Stats, float], None] | None = None,
) -> list[Stats]:
    """
    Run detection over a video and write an annotated copy.

    Only every `frame_stride`-th frame is processed. The output is written at
    a reduced frame rate so the clip still plays back at the original speed.

    `on_preview` is called every `preview_every` processed frames with the
    annotated frame (BGR), its stats and a progress value between 0 and 1.
    Returns one Stats entry per processed frame.
    """
    free_classes = list(free_classes)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Could not open the video. Try an mp4 encoded with H.264.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(fps / frame_stride, 1.0),
        (width, height),
    )

    history: list[Stats] = []
    index = 0
    processed = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if index % frame_stride == 0:
                dets = run_detection(model, frame, free_classes, conf, iou, imgsz)
                annotated = draw_detections(frame, dets, show_labels, show_conf)
                writer.write(annotated)

                stats = summarize(dets)
                history.append(stats)
                processed += 1

                if on_preview and processed % preview_every == 0:
                    progress = min(index / total_frames, 1.0) if total_frames else 0.0
                    on_preview(annotated, stats, progress)
            index += 1
    finally:
        cap.release()
        writer.release()

    return history


def make_browser_playable(video_path: str | Path) -> Path:
    """
    OpenCV writes mp4v, which most browsers refuse to play. If ffmpeg is on the
    machine, re-encode to H.264. Otherwise return the original file untouched.
    """
    video_path = Path(video_path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return video_path

    fixed = video_path.with_name(video_path.stem + "_h264.mp4")
    cmd = [
        ffmpeg, "-y", "-i", str(video_path),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(fixed),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (subprocess.CalledProcessError, OSError):
        return video_path
    return fixed