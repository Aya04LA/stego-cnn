"""Demo app (plan section 10), CNN side.

    streamlit run app/streamlit_app.py

Tabs: Hide, Reveal, Analyze (LSB plane, KV residual, CNN score + Grad-CAM).
Set STEGO_CNN_CKPT to a model_pXXX.pt produced by src.train_cnn to enable the score.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv.spatial import bit_plane, local_variance  # noqa: E402
from src.filters import KV, residual  # noqa: E402
from src.stego import capacity, decode, encode  # noqa: E402

st.set_page_config(page_title="LSB Stego · CNN", layout="wide")

# System font, size-specific tracking, instant press feedback, reduced-motion /
# reduced-transparency fallbacks.
st.markdown("""
<style>
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { letter-spacing: -0.02em; line-height: 1.05; font-weight: 700; }
h2, h3 { letter-spacing: -0.01em; line-height: 1.15; }
p, li, label { line-height: 1.5; }
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; transition: transform 100ms ease-out;
}
.stButton > button:active, .stDownloadButton > button:active { transform: scale(0.97); }
.note {
  padding: .75rem 1rem; border-radius: 12px;
  background: rgba(255, 196, 0, .12); border: 1px solid rgba(255, 196, 0, .35);
  backdrop-filter: blur(12px) saturate(160%);
}
@media (prefers-reduced-motion: reduce) {
  .stButton > button, .stDownloadButton > button { transition: none; }
  .stButton > button:active, .stDownloadButton > button:active { transform: none; }
}
@media (prefers-reduced-transparency: reduce) {
  .note { backdrop-filter: none; background: #fff6d6; }
}
@media (prefers-contrast: more) { .note { border: 2px solid #8a6d00; } }
</style>
""", unsafe_allow_html=True)


def to_gray(file):
    """Return (uint8 grayscale array, was_converted)."""
    im = Image.open(file)
    converted = im.mode != "L"
    return np.array(im.convert("L"), dtype=np.uint8), converted


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def parse_key(text):
    text = text.strip()
    if not text:
        return None
    if not text.lstrip("-").isdigit():
        st.error("The key must be a whole number (or empty for sequential placement).")
        st.stop()
    return int(text)


@st.cache_resource
def load_cnn(path):
    import torch
    from src.models.cnn import build_model
    ck = torch.load(path, map_location="cpu")
    m = build_model(ck["model"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


st.title("LSB steganography & steganalysis")
st.markdown('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. The key chooses pixel positions; '
            'it is <b>not</b> encryption.</div>', unsafe_allow_html=True)

hide, reveal, analyze = st.tabs(["Hide", "Reveal", "Analyze"])

with hide:
    f = st.file_uploader("Cover image", type=["png", "pgm", "bmp", "tif", "tiff", "jpg", "jpeg"],
                         key="hide_up")
    msg = st.text_area("Message")
    key = st.text_input("Key (integer; empty = sequential)", "42", key="hide_key")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.info("Converted to grayscale.")
        st.caption(f"Capacity: {capacity(img):,} bytes")
        if st.button("Hide message"):
            try:
                out = encode(img, msg.encode("utf-8"), parse_key(key))
            except ValueError as e:
                st.error(str(e))
            else:
                c1, c2 = st.columns(2)
                c1.image(img, caption="cover", clamp=True)
                c2.image(out, caption="stego", clamp=True)
                st.download_button("Download stego PNG", png_bytes(out), "stego.png", "image/png")

with reveal:
    f = st.file_uploader("Stego PNG", type=["png"], key="rev_up")
    key = st.text_input("Key", "42", key="rev_key")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.warning("Image was not grayscale; converted, which may destroy the message.")
        result = decode(img, parse_key(key))
        if result is None:  # never `if not result`: b"" is a valid empty message
            st.error("No valid message.")
        else:
            st.success(f"Found {len(result)} bytes.")
            st.code(result.decode("utf-8", errors="replace") or "(empty message)")

with analyze:
    f = st.file_uploader("Image to analyze", type=["png", "pgm", "bmp", "tif", "tiff"], key="an_up")
    if f:
        img, conv = to_gray(f)
        if conv:
            st.info("Converted to grayscale.")
        res = np.abs(residual(img, KV))
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="image", clamp=True)
        c2.image(bit_plane(img), caption="LSB plane", clamp=True)
        c3.image(np.clip(res * 40, 0, 255).astype(np.uint8), caption="|KV residual| ×40", clamp=True)
        st.caption(f"Median local variance (texture): {np.median(local_variance(img)):.1f}")

        ckpt = os.environ.get("STEGO_CNN_CKPT", "")
        if ckpt and Path(ckpt).exists():
            from src.gradcam import gradcam
            model, ck = load_cnn(ckpt)
            score, cam = gradcam(model, img)
            st.metric(f"CNN {ck['model']} logit (threshold {ck['threshold']:.3f})", f"{score:.3f}",
                      "stego" if score >= ck["threshold"] else "cover")
            st.image((cam * 255).astype(np.uint8), caption="Grad-CAM", clamp=True)
        else:
            st.caption("Set STEGO_CNN_CKPT to a trained checkpoint to see the CNN score and Grad-CAM.")
