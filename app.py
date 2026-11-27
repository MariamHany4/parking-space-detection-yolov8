"""
Parking Spot Finder
A Streamlit app that runs a YOLOv8 model on parking lot photos and videos
and tells you how many spots are free.

Run locally with:  streamlit run app.py
(Optional: drop config.toml into a .streamlit/ folder so sliders match the theme.)
"""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import utils

DEFAULT_WEIGHTS = os.environ.get("MODEL_PATH", "models/best.pt")

st.set_page_config(
    page_title="Parking Spot Finder",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling (dark theme)
# --------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@500;600;700;800&family=Figtree:wght@400;500;600;700&display=swap');

@property --n { syntax: '<integer>'; inherits: false; initial-value: 0; }
@property --p { syntax: '<number>';  inherits: false; initial-value: 0; }
@property --a { syntax: '<angle>';   inherits: false; initial-value: 0deg; }

:root {
    color-scheme: dark;
    --bg: #07090D;
    --glass: rgba(255,255,255,0.035);
    --line: rgba(255,255,255,0.08);
    --text: #EEF2F8;
    --muted: #8C97AB;
    --free: #35F2A0;
    --taken: #FF5468;
    --amber: #FFC53D;
    --display: 'Unbounded', sans-serif;
    --body: 'Figtree', sans-serif;
}

/* Tones drive the verdict pill, the hero glow and the big number */
.tone-open  { --tone: #35F2A0; --tone-rgb: 53,242,160; }
.tone-busy  { --tone: #FFC53D; --tone-rgb: 255,197,61; }
.tone-tight { --tone: #FF9A4D; --tone-rgb: 255,154,77; }
.tone-full  { --tone: #FF5468; --tone-rgb: 255,84,104; }
.tone-idle  { --tone: #8C97AB; --tone-rgb: 140,151,171; }

/* ---------- Base + ambient background ---------- */
.stApp { background: var(--bg); color: var(--text); font-family: var(--body); }
.stApp::before {
    content: ""; position: fixed; inset: -25%; z-index: 0; pointer-events: none;
    background:
        radial-gradient(40% 35% at 78% 12%, rgba(53,242,160,0.16), transparent 70%),
        radial-gradient(38% 34% at 12% 8%, rgba(255,197,61,0.12), transparent 70%),
        radial-gradient(45% 40% at 55% 95%, rgba(91,140,255,0.12), transparent 70%);
    filter: blur(30px);
    animation: drift 26s ease-in-out infinite alternate;
}
.stApp::after {
    content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background-image:
        linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 64px 64px;
    -webkit-mask-image: radial-gradient(70% 60% at 50% 0%, #000, transparent 75%);
            mask-image: radial-gradient(70% 60% at 50% 0%, #000, transparent 75%);
}
@keyframes drift {
    from { transform: translate3d(-2%, -1%, 0) scale(1); }
    to   { transform: translate3d(3%, 2%, 0) scale(1.08); }
}
[data-testid="stAppViewContainer"] { position: relative; z-index: 1; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1240px; }
footer { visibility: hidden; }
hr { border-color: var(--line); }
.stApp, [data-testid="stMarkdownContainer"], label, .stButton button, .stDownloadButton button {
    font-family: var(--body);
}

/* ---------- Masthead ---------- */
.stApp .masthead h1 {
    font-family: var(--display) !important;
    font-weight: 700 !important;
    font-size: clamp(2.2rem, 5.2vw, 4.2rem) !important;
    line-height: 1.05 !important;
    letter-spacing: -0.035em !important;
    margin: 0 0 1.1rem 0 !important; padding: 0 !important;
    color: var(--text) !important;
}
.masthead h1 .hl { color: var(--free); text-shadow: 0 0 32px rgba(53,242,160,0.45); }
.masthead p { font-size: 1.06rem; line-height: 1.6; color: var(--muted); max-width: 38rem; margin: 0; }

/* ---------- The 3D parking lot ---------- */
.lot-stage {
    perspective: 1100px; perspective-origin: 50% 0%;
    height: 210px; margin: 0.6rem 0 1.6rem; overflow: hidden;
    -webkit-mask-image: linear-gradient(180deg, transparent 0, #000 32%, #000 66%, transparent 100%);
            mask-image: linear-gradient(180deg, transparent 0, #000 32%, #000 66%, transparent 100%);
}
.lot3d {
    transform: rotateX(58deg) scale(1.12); transform-origin: 50% 0;
    background: linear-gradient(180deg, #0F141D, #0A0E14);
    border: 1px solid var(--line); border-radius: 10px;
    box-shadow: 0 0 80px rgba(255,197,61,0.07);
}
.lot-row { display: flex; height: 112px; }
.lot-row.top { border-bottom: 3px solid rgba(255,197,61,0.7); }
.lot-row.bottom { border-top: 3px solid rgba(255,197,61,0.7); }
.lane {
    height: 46px;
    background: repeating-linear-gradient(90deg, rgba(255,197,61,0.55) 0 28px, transparent 28px 60px) center / 100% 3px no-repeat;
}
.bay { flex: 1; position: relative; border-left: 3px solid rgba(255,197,61,0.75); display: grid; place-items: center; }
.bay:last-child { border-right: 3px solid rgba(255,197,61,0.75); }

/* Cars (shared by the hero lot and the lot map) */
.car {
    position: absolute; inset: 12% 18%;
    border-radius: 12px 12px 9px 9px;
    background: linear-gradient(180deg, var(--c, #5E6B85), color-mix(in srgb, var(--c, #5E6B85) 65%, #000));
    box-shadow: 0 8px 16px -4px rgba(0,0,0,0.85), inset 0 1px 0 rgba(255,255,255,0.25);
}
.car::before {
    content: ""; position: absolute; left: 11%; right: 11%; top: 20%; height: 30%;
    border-radius: 5px 5px 3px 3px;
    background: linear-gradient(180deg, rgba(8,11,16,0.92), rgba(22,28,38,0.85));
}
.car::after {
    content: ""; position: absolute; left: 7%; right: 7%; bottom: 5%; height: 10%;
    background:
        radial-gradient(circle at 12% 50%, var(--taken) 0 2.5px, transparent 3.5px),
        radial-gradient(circle at 88% 50%, var(--taken) 0 2.5px, transparent 3.5px);
    filter: drop-shadow(0 0 4px rgba(255,84,104,0.9));
}
.lot-row .car { inset: 10% 20%; animation: park 0.95s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i) * 70ms + 150ms); }
.lot-row.top .car { --dy: -170%; }
.lot-row.bottom .car { --dy: 170%; transform: rotate(180deg); }
@keyframes park {
    from { translate: 0 var(--dy, 80%); opacity: 0; }
    to   { translate: 0 0; opacity: 1; }
}

/* Free bays */
.bay.free::after, .b.f::after {
    content: ""; position: absolute; inset: 10% 14%;
    border: 1.5px dashed rgba(53,242,160,0.55); border-radius: 10px;
    background: rgba(53,242,160,0.06);
    animation: glow 2.8s ease-in-out infinite; animation-delay: var(--d, 0s);
}
.bay.free span, .b.f span {
    position: relative; z-index: 1;
    font-family: var(--display); font-weight: 700; font-size: 1.5rem;
    color: var(--free); text-shadow: 0 0 18px rgba(53,242,160,0.9);
    animation: glow 2.8s ease-in-out infinite; animation-delay: var(--d, 0s);
}
@keyframes glow { 0%, 100% { opacity: 0.4; } 50% { opacity: 1; } }

/* ---------- Result cards ---------- */
.stats { display: flex; flex-direction: column; gap: 12px; }
.card {
    background: linear-gradient(180deg, rgba(255,255,255,0.055), rgba(255,255,255,0.02));
    border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px;
    backdrop-filter: blur(14px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06), 0 18px 40px -26px rgba(0,0,0,0.9);
}
.hero-card {
    position: relative; border-radius: 26px; padding: 20px 24px 20px;
    border-color: rgba(var(--tone-rgb), 0.28);
    background:
        radial-gradient(120% 90% at 100% 0%, rgba(var(--tone-rgb), 0.17), transparent 60%),
        linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.015));
    box-shadow: 0 30px 70px -34px rgba(var(--tone-rgb), 0.55), inset 0 1px 0 rgba(255,255,255,0.07);
}
.hero-card::before {
    content: ""; position: absolute; inset: -1px; border-radius: inherit; padding: 1.5px; pointer-events: none;
    background: conic-gradient(from var(--a), transparent 0 70%, rgba(var(--tone-rgb), 0.95) 88%, transparent 100%);
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor; mask-composite: exclude;
    animation: spin 7s linear infinite;
}
@keyframes spin { to { --a: 360deg; } }

.verdict {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 13px 5px 11px; border-radius: 999px;
    font-size: 0.84rem; font-weight: 600; color: var(--tone);
    background: rgba(var(--tone-rgb), 0.12); border: 1px solid rgba(var(--tone-rgb), 0.3);
}
.verdict i { width: 7px; height: 7px; border-radius: 50%; background: var(--tone); box-shadow: 0 0 10px var(--tone); }

.num {
    font-family: var(--display); font-weight: 700; line-height: 1;
    font-variant-numeric: tabular-nums; color: var(--tone, var(--text));
}
.hero-card .num {
    font-size: clamp(4.2rem, 7vw, 6.4rem); margin: 20px 0 10px;
    text-shadow: 0 0 44px rgba(var(--tone-rgb), 0.5);
}
.mini .num { font-size: 1.9rem; }
.num.red { color: var(--taken); }
.num.white { color: var(--text); }
.stat-label { font-size: 0.92rem; color: var(--muted); margin-top: 8px; }
.hero-card .stat-label { margin-top: 0; font-size: 1rem; }
.mini-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }

.count { animation: count 1.3s cubic-bezier(.2,.8,.2,1) both; counter-reset: n var(--n); }
.count::before { content: counter(n); }
@keyframes count { from { --n: 0; } to { --n: var(--t); } }

/* Occupancy ring */
.ring-card { display: flex; align-items: center; gap: 18px; }
.ring {
    --tp: 0; width: 96px; height: 96px; flex: none; border-radius: 50%;
    background: conic-gradient(var(--taken) calc(var(--p) * 1%), var(--free) 0);
    display: grid; place-items: center;
    animation: fill 1.4s cubic-bezier(.2,.8,.2,1) both;
    filter: drop-shadow(0 0 16px rgba(53,242,160,0.22));
}
@keyframes fill { from { --p: 0; } to { --p: var(--tp); } }
.ring-hole {
    width: 72px; height: 72px; border-radius: 50%; background: #0B1017;
    display: grid; place-items: center;
    font-family: var(--display); font-weight: 600; font-size: 0.95rem;
}
.ring-text { font-size: 0.95rem; color: var(--muted); line-height: 1.5; }
.ring-text b { color: var(--text); font-weight: 700; }

/* ---------- Lot map ---------- */
.board-wrap { margin-top: 1.4rem; border-radius: 22px; padding: 20px 22px 22px; }
.board-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.board-title { font-family: var(--display); font-weight: 600; font-size: 1rem; letter-spacing: -0.01em; }
.legend { display: flex; gap: 18px; font-size: 0.86rem; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }
.board {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(54px, 1fr)); gap: 8px;
    padding: 14px; border-radius: 14px; background: #090D13; border: 1px solid var(--line);
}
.b {
    position: relative; aspect-ratio: 3 / 5; border-radius: 8px;
    border: 1.5px solid rgba(255,197,61,0.28); background: rgba(255,255,255,0.015);
    display: grid; place-items: center;
}
.b.f { border-style: dashed; border-color: rgba(53,242,160,0.6); }
.b.f::after { inset: 0; border: 0; border-radius: 6px; }
.b.f span { font-size: 1.1rem; }
.board .car {
    inset: 10% 16%; --dy: 60%;
    animation: park 0.7s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i) * 22ms);
}
.board-note { margin: 10px 2px 0; font-size: 0.84rem; color: var(--muted); }


/* ---------- Lot map that mirrors the photo ---------- */
.plan {
    position: relative; margin: 0 auto; overflow: hidden;
    width: min(100%, calc(var(--r) * 560px)); aspect-ratio: var(--r);
    border-radius: 14px; border: 1px solid var(--line); background: #090D13;
    background-image:
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 28px 28px;
}
.pb {
    position: absolute; border-radius: 6px;
    border: 1.5px solid rgba(255,197,61,0.38); background: rgba(255,255,255,0.02);
}
.pb.f {
    border: 1.5px dashed rgba(53,242,160,0.7); background: rgba(53,242,160,0.09);
    display: grid; place-items: center;
}
.pb.f span {
    font-family: var(--display); font-weight: 700; font-size: clamp(0.6rem, 1.3vw, 1.3rem);
    color: var(--free); text-shadow: 0 0 14px rgba(53,242,160,0.9);
    animation: glow 2.8s ease-in-out infinite; animation-delay: var(--d, 0s);
}
.pb .car {
    inset: 8% 12%; --dy: 50%;
    animation: park 0.7s cubic-bezier(.2,.8,.2,1) both; animation-delay: calc(var(--i) * 25ms);
}
/* cars that sit sideways in the photo: windshield on the right, tail lights on the left */
.car.h { background: linear-gradient(90deg, color-mix(in srgb, var(--c, #5E6B85) 65%, #000), var(--c, #5E6B85)); }
.car.h::before { left: auto; right: 14%; top: 11%; bottom: 11%; width: 28%; height: auto; border-radius: 3px 5px 5px 3px; }
.car.h::after {
    left: 5%; right: auto; top: 8%; bottom: 8%; width: 9%; height: auto;
    background:
        radial-gradient(circle at 50% 12%, var(--taken) 0 2.5px, transparent 3.5px),
        radial-gradient(circle at 50% 88%, var(--taken) 0 2.5px, transparent 3.5px);
}

/* ---------- Pills, empty states ---------- */
.pill {
    display: inline-flex; align-items: center; gap: 9px; padding: 7px 13px; margin-bottom: 0.9rem;
    border: 1px solid var(--line); background: var(--glass); border-radius: 999px;
    font-size: 0.86rem; color: var(--text);
}
.pill .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--free); box-shadow: 0 0 10px var(--free); }
.pill .names { color: var(--muted); font-size: 0.8rem; }

.empty-state {
    border: 1.5px dashed rgba(255,197,61,0.38); border-radius: 22px;
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    padding: 2rem 2rem 1.8rem; margin-top: 1rem; backdrop-filter: blur(10px);
}
.empty-state strong { display: block; font-family: var(--display); font-weight: 600; font-size: 1.15rem; margin-bottom: 0.5rem; }
.empty-state p { color: var(--muted); margin: 0 0 1.4rem; max-width: 36rem; line-height: 1.6; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
.step {
    display: flex; align-items: center; gap: 12px; padding: 12px 14px;
    border: 1px solid var(--line); border-radius: 12px; background: rgba(255,255,255,0.025);
    font-size: 0.92rem;
}
.step b {
    flex: none; width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
    background: rgba(255,197,61,0.14); color: var(--amber);
    font-family: var(--display); font-size: 0.72rem; font-weight: 700;
}

/* ---------- Streamlit widgets ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--glass); border: 1.5px dashed rgba(255,197,61,0.45);
    border-radius: 18px; transition: border-color .2s, box-shadow .2s, background .2s;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--amber); background: rgba(255,197,61,0.04);
    box-shadow: 0 0 0 4px rgba(255,197,61,0.08);
}
[data-testid="stImage"] { position: relative; overflow: hidden; border-radius: 18px; }
[data-testid="stImage"] img {
    border-radius: 18px; border: 1px solid var(--line);
    box-shadow: 0 30px 70px -34px rgba(0,0,0,0.95);
}
/* one scan sweep + viewfinder corners when an image appears */
[data-testid="stImage"]::after {
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 16%; pointer-events: none; opacity: 0;
    background: linear-gradient(180deg, transparent, rgba(53,242,160,0.26));
    border-bottom: 1.5px solid rgba(53,242,160,0.85);
    animation: scan 1.7s cubic-bezier(.5,0,.3,1) 1 both;
}
@keyframes scan {
    0%   { transform: translateY(-100%); opacity: 1; }
    90%  { opacity: 1; }
    100% { transform: translateY(620%); opacity: 0; }
}
[data-testid="stImage"]::before {
    content: ""; position: absolute; inset: 12px; z-index: 2; pointer-events: none; opacity: 0.85;
    background:
        linear-gradient(var(--free), var(--free)) top left / 22px 2px no-repeat,
        linear-gradient(var(--free), var(--free)) top left / 2px 22px no-repeat,
        linear-gradient(var(--free), var(--free)) top right / 22px 2px no-repeat,
        linear-gradient(var(--free), var(--free)) top right / 2px 22px no-repeat,
        linear-gradient(var(--free), var(--free)) bottom left / 22px 2px no-repeat,
        linear-gradient(var(--free), var(--free)) bottom left / 2px 22px no-repeat,
        linear-gradient(var(--free), var(--free)) bottom right / 22px 2px no-repeat,
        linear-gradient(var(--free), var(--free)) bottom right / 2px 22px no-repeat;
}
[data-testid="stVideo"] video {
    border-radius: 18px; border: 1px solid var(--line);
    box-shadow: 0 30px 70px -34px rgba(0,0,0,0.95);
}
[data-testid="stExpander"], [data-testid="stAlert"] {
    background: var(--glass); border: 1px solid var(--line); border-radius: 14px;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(14,19,27,0.92), rgba(8,11,16,0.96));
    border-right: 1px solid var(--line); backdrop-filter: blur(18px);
}
[data-testid="stSidebar"] h2 { font-family: var(--display); font-weight: 700; font-size: 1.3rem; letter-spacing: -0.02em; }
[data-testid="stSidebar"] h3 { font-family: var(--display); font-weight: 600; font-size: 0.95rem; letter-spacing: -0.01em; }
.stApp h2, .stApp h3 { font-family: var(--display); letter-spacing: -0.02em; }

/* Progress */
[data-testid="stProgress"] [role="progressbar"] > div,
[data-baseweb="progress-bar"] > div > div > div {
    background: linear-gradient(90deg, var(--amber), var(--free)) !important;
}

/* Buttons */
button[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {
    background: var(--amber); color: #14110A; border: none; font-weight: 700;
    border-radius: 12px; padding: 0.55rem 1rem; transition: box-shadow .2s, transform .1s;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton button[kind="primary"]:hover {
    background: var(--amber); color: #14110A;
    box-shadow: 0 0 0 4px rgba(255,197,61,0.18), 0 14px 34px -10px rgba(255,197,61,0.7);
}
button[data-testid="stBaseButton-primary"]:active { transform: scale(0.98); }
button[data-testid="stBaseButton-secondary"], .stDownloadButton button {
    background: var(--glass); color: var(--text); border: 1px solid var(--line); border-radius: 12px;
    transition: border-color .2s, color .2s;
}
button[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton button:hover {
    border-color: var(--amber); color: var(--amber);
}

/* Tabs as a segmented control */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; width: fit-content; padding: 5px;
    background: var(--glass); border: 1px solid var(--line); border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
    height: auto; padding: 9px 24px; border-radius: 10px; background: transparent;
    font-weight: 600; transition: background .2s;
}
.stTabs [data-baseweb="tab"] p { color: var(--muted); font-size: 1rem; }
.stTabs [data-baseweb="tab"]:hover p { color: var(--text); }
.stTabs [aria-selected="true"] { background: var(--amber); }
.stTabs [aria-selected="true"] p { color: #14110A; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }

@media (max-width: 700px) {
    .lot-stage { height: 150px; }
    .lot-row { height: 80px; }
    .lane { height: 30px; }
    .hero-card { padding: 18px; }
}
@media (prefers-reduced-motion: reduce) {
    .stApp::before, .hero-card::before, .bay.free::after, .bay.free span, .b.f::after, .b.f span,
    .lot-row .car, .board .car, .pb .car, .pb.f span, .count, .ring, [data-testid="stImage"]::after { animation: none !important; }
    .count::before { content: var(--t); }
    .ring { --p: var(--tp); }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------

CAR_COLORS = ["#7C8AA5", "#A6B1C6", "#4F5D78", "#C9D1DF", "#8E6C9E", "#5E86B0", "#B0645F", "#6C9A88"]

# O = occupied bay, F = free bay. Purely decorative.
HERO_TOP = "OOFOOOFOFOO"
HERO_BOTTOM = "OFOOOOFOOFO"

FREE_HEX, TAKEN_HEX, MUTED_HEX = "#35F2A0", "#FF5468", "#8C97AB"


def lot_row(pattern: str, side: str) -> str:
    bays = []
    for i, ch in enumerate(pattern):
        if ch == "O":
            color = CAR_COLORS[(i * 3 + (0 if side == "top" else 5)) % len(CAR_COLORS)]
            bays.append(f'<div class="bay"><i class="car" style="--c:{color};--i:{i}"></i></div>')
        else:
            bays.append(f'<div class="bay free" style="--d:{(i % 4) * 0.45:.2f}s"><span>P</span></div>')
    return f'<div class="lot-row {side}">' + "".join(bays) + "</div>"


def lot_html() -> str:
    return (
        '<div class="lot-stage"><div class="lot3d">'
        + lot_row(HERO_TOP, "top")
        + '<div class="lane"></div>'
        + lot_row(HERO_BOTTOM, "bottom")
        + "</div></div>"
    )


def tone_for(free: int, total: int) -> tuple[str, str]:
    """Pick a colour tone and a plain-language verdict for the lot."""
    if total <= 0:
        return "idle", "No spots detected"
    if free <= 0:
        return "full", "Lot is full"
    occupancy = (total - free) / total * 100
    if occupancy < 50:
        return "open", "Plenty of room"
    if occupancy < 85:
        return "busy", "Filling up"
    return "tight", "Almost full"


def num(value, cls: str = "") -> str:
    """A big number. Whole numbers count up from zero when they appear."""
    if isinstance(value, (int, np.integer)):
        v = int(value)
        return f'<div class="num count {cls}" style="--t:{v}" role="img" aria-label="{v}"></div>'
    return f'<div class="num {cls}">{value}</div>'


def hero_card(value, label: str, free: int, total: int) -> str:
    tone, verdict = tone_for(free, total)
    return (
        f'<div class="card hero-card tone-{tone}">'
        f'<span class="verdict"><i></i>{verdict}</span>'
        f"{num(value)}"
        f'<div class="stat-label">{label}</div>'
        "</div>"
    )


def mini_card(value, label: str, cls: str = "white") -> str:
    return f'<div class="card mini">{num(value, cls)}<div class="stat-label">{label}</div></div>'


def stats_html(stats: utils.Stats) -> str:
    """Free spots as the big number, then taken, total and an occupancy ring."""
    pct = stats.occupancy
    ring = (
        '<div class="card ring-card">'
        f'<div class="ring" style="--tp:{pct:.1f}"><div class="ring-hole">{pct:.0f}%</div></div>'
        f'<div class="ring-text"><b>{stats.taken}</b> of <b>{stats.total}</b> spots are taken</div>'
        "</div>"
    )
    return (
        '<div class="stats">'
        + hero_card(stats.free, "Free spots", stats.free, stats.total)
        + '<div class="mini-row">'
        + mini_card(stats.taken, "Taken", "red")
        + mini_card(stats.total, "Detected", "white")
        + "</div>"
        + ring
        + "</div>"
    )


def board_html(stats: utils.Stats, cap: int = 40) -> str:
    """A bird's-eye lot map drawn from the counts. Each block is one spot (or a share of them)."""
    total = stats.total
    if total <= 0:
        return ""

    if total > cap:
        n = cap
        free_n = round(stats.free / total * cap)
        if stats.free > 0:
            free_n = max(1, free_n)
        if stats.free < total:
            free_n = min(free_n, cap - 1)
        note = f'<p class="board-note">Layout is illustrative. Each block stands for about {total / cap:.1f} spots.</p>'
    else:
        n, free_n, note = total, stats.free, '<p class="board-note">Layout is illustrative.</p>'

    rng = random.Random(f"{stats.free}-{stats.taken}")
    free_idx = set(rng.sample(range(n), free_n))

    cells = []
    for i in range(n):
        if i in free_idx:
            cells.append(f'<div class="b f" style="--d:{(i % 5) * 0.4:.1f}s"><span>P</span></div>')
        else:
            color = CAR_COLORS[rng.randrange(len(CAR_COLORS))]
            cells.append(f'<div class="b"><i class="car" style="--c:{color};--i:{i}"></i></div>')

    return (
        '<div class="card board-wrap">'
        '<div class="board-head"><span class="board-title">Spot overview</span>'
        '<span class="legend">'
        f'<span><i style="background:{FREE_HEX}"></i>{stats.free} free</span>'
        f'<span><i style="background:#8E9BB5"></i>{stats.taken} taken</span>'
        "</span></div>"
        f'<div class="board">{"".join(cells)}</div>{note}</div>'
    )


# --------------------------------------------------------------------------
# Lot map built from the real detection boxes
# --------------------------------------------------------------------------

_BOX_FIELDS = ("xyxy", "box", "bbox")
_BOX_KEYS = (("x1", "y1", "x2", "y2"), ("xmin", "ymin", "xmax", "ymax"), ("left", "top", "right", "bottom"))
_CLS_FIELDS = ("class_name", "cls_name", "name", "label", "class", "cls", "class_id", "category")


def _get(d, key):
    if isinstance(d, dict):
        return d.get(key)
    return getattr(d, key, None)


def _four(v):
    try:
        arr = np.asarray(v, dtype=float).reshape(-1)
    except Exception:
        return None
    return arr[:4].tolist() if arr.size >= 4 else None


def _box_of(d):
    if isinstance(d, (list, tuple, np.ndarray)):
        return _four(d)
    for f in _BOX_FIELDS:
        v = _get(d, f)
        if v is not None:
            b = _four(v)
            if b:
                return b
    for keys in _BOX_KEYS:
        vals = [_get(d, k) for k in keys]
        if all(v is not None for v in vals):
            return _four(vals)
    return None


def _is_free_of(d, names, free_set):
    def resolve(v):
        if isinstance(v, str):
            return v.lower() in free_set
        try:
            idx = int(v)
        except (TypeError, ValueError):
            return None
        return str(names[idx]).lower() in free_set if 0 <= idx < len(names) else None

    if isinstance(d, (list, tuple, np.ndarray)):
        return resolve(d[5]) if len(d) >= 6 else None
    for f in _CLS_FIELDS:
        v = _get(d, f)
        if v is not None:
            r = resolve(v)
            if r is not None:
                return r
    return None


def extract_boxes(detections, names, free_classes, w, h, stats):
    """Return [(x1, y1, x2, y2, is_free), ...] or None if the boxes can't be read reliably."""
    free_set = {str(c).lower() for c in free_classes}

    def parse(items):
        out = []
        for d in items:
            b, fr = _box_of(d), _is_free_of(d, names, free_set)
            if b is None or fr is None:
                return None
            x1, y1, x2, y2 = b
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:  # normalised coordinates
                x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h
            if x2 <= x1 or y2 <= y1:
                return None
            out.append((x1, y1, x2, y2, fr))
        return out

    candidates = [detections]
    try:
        candidates.append(utils.detections_to_df(detections).to_dict("records"))
    except Exception:
        pass
    for items in candidates:
        try:
            boxes = parse(list(items))
        except Exception:
            boxes = None
        # Only trust the boxes if they agree with the counts shown next to them.
        if boxes and len(boxes) == stats.total and sum(b[4] for b in boxes) == stats.free:
            return boxes
    return None


def plan_html(boxes, w: int, h: int, stats: utils.Stats) -> str:
    """A top-down map with every spot placed where it appears in the photo."""
    rng = random.Random(f"{len(boxes)}-{stats.free}")
    cells = []
    for i, (x1, y1, x2, y2, is_free) in enumerate(boxes):
        pos = (
            f"left:{x1 / w * 100:.2f}%;top:{y1 / h * 100:.2f}%;"
            f"width:{(x2 - x1) / w * 100:.2f}%;height:{(y2 - y1) / h * 100:.2f}%"
        )
        if is_free:
            cells.append(f'<div class="pb f" style="{pos};--d:{(i % 5) * 0.4:.1f}s"><span>P</span></div>')
        else:
            color = CAR_COLORS[rng.randrange(len(CAR_COLORS))]
            side = " h" if (x2 - x1) > (y2 - y1) * 1.05 else ""
            cells.append(
                f'<div class="pb" style="{pos}"><i class="car{side}" style="--c:{color};--i:{min(i, 40)}"></i></div>'
            )
    return (
        '<div class="card board-wrap">'
        '<div class="board-head"><span class="board-title">Lot map</span>'
        '<span class="legend">'
        f'<span><i style="background:{FREE_HEX}"></i>{stats.free} free</span>'
        f'<span><i style="background:#8E9BB5"></i>{stats.taken} taken</span>'
        "</span></div>"
        f'<div class="plan" style="--r:{w / h:.4f}">{"".join(cells)}</div>'
        '<p class="board-note">Every spot sits where it appears in your photo.</p></div>'
    )


def empty_state(title: str, body: str, steps: list[str]) -> None:
    step_html = "".join(f"<div class='step'><b>{i}</b><span>{s}</span></div>" for i, s in enumerate(steps, 1))
    st.markdown(
        f'<div class="empty-state"><strong>{title}</strong><p>{body}</p><div class="steps">{step_html}</div></div>',
        unsafe_allow_html=True,
    )


def occupancy_chart(free: list[int], taken: list[int], stride: int) -> alt.Chart:
    df = pd.DataFrame({"Frame": range(1, len(free) + 1), "Free": free, "Taken": taken})
    df = df.melt("Frame", var_name="Status", value_name="Spots")
    base = alt.Chart(df).encode(
        x=alt.X("Frame:Q", title=f"Processed frame (every {stride}th)"),
        y=alt.Y("Spots:Q", stack=None, title="Spots"),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(domain=["Free", "Taken"], range=[FREE_HEX, TAKEN_HEX]),
            legend=alt.Legend(orient="top", title=None, labelColor="#C5CDDB", symbolType="circle"),
        ),
    )
    chart = base.mark_area(opacity=0.14, interpolate="monotone") + base.mark_line(
        strokeWidth=2.6, interpolate="monotone"
    )
    return (
        chart.properties(height=300)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(255,255,255,0.06)",
            domainColor="rgba(255,255,255,0.12)",
            tickColor="rgba(255,255,255,0.12)",
            labelColor=MUTED_HEX,
            titleColor=MUTED_HEX,
        )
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
    "<p>Upload a photo or a short clip of a parking lot. The model marks each bay as free or taken "
    "and counts them for you. An elevated or overhead view works best.</p>"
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
            ["Upload a photo", "Detection runs automatically", "Read the free count"],
        )
    else:
        pil_image = Image.open(image_file).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        with st.spinner("Counting spots..."):
            detections = utils.run_detection(model, image_bgr, free_classes, conf, iou, imgsz)

        annotated = utils.draw_detections(image_bgr, detections, show_labels, show_conf)
        stats = utils.summarize(detections)

        left, right = st.columns([3, 1.3], gap="large")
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

        img_h, img_w = image_bgr.shape[:2]
        boxes = extract_boxes(detections, names, free_classes, img_w, img_h, stats)
        if boxes:
            st.markdown(plan_html(boxes, img_w, img_h, stats), unsafe_allow_html=True)
        else:
            st.markdown(board_html(stats), unsafe_allow_html=True)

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
            ["Upload a clip", "Choose how many frames to skip", "Run detection"],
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
            live_left, live_right = st.columns([3, 1.3], gap="large")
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

            player, summary = st.columns([3, 1.3], gap="large")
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
                    avg_taken = sum(result["taken"]) / len(result["taken"])
                    avg_total = avg_free + avg_taken
                    st.markdown(
                        '<div class="stats">'
                        + hero_card(int(round(avg_free)), "Free spots on average", avg_free, avg_total)
                        + '<div class="mini-row">'
                        + mini_card(min(free_series), "Fewest free")
                        + mini_card(max(free_series), "Most free")
                        + "</div></div>",
                        unsafe_allow_html=True,
                    )

            if len(result["free"]) > 1:
                st.subheader("Free and taken spots over time")
                st.altair_chart(
                    occupancy_chart(result["free"], result["taken"], result["stride"]),
                    use_container_width=True,
                    theme=None,
                )