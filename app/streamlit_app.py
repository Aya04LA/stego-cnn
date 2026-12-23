"""Demo app (plan section 10), CNN side.

    streamlit run app/streamlit_app.py

Tabs: Try an example, Hide, Reveal, Analyze (LSB plane, KV residual, CNN score + Grad-CAM).
The score uses models/cnn.pt (facts in models/card.json). Set STEGO_CNN_CKPT to use another
model_pXXX.pt from src.train_cnn.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cv.spatial import bit_plane, local_variance  # noqa: E402
from src.filters import KV, residual  # noqa: E402
from src.demo import (EXAMPLES, PAYLOADS, hide_random, load_card, load_example,  # noqa: E402
                      model_view, outcome, verdict)
from src.stego import capacity, decode, encode  # noqa: E402

CKPT = Path(os.environ.get("STEGO_CNN_CKPT") or ROOT / "models" / "cnn.pt")
CARD = load_card(ROOT / "models" / "card.json")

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


def model_note():
    c = CARD
    return (f"{c['name']}. **Preliminary**: {c['run']}, trained on {c['trained_on']}. "
            f"Test AUC {c['test_auc']:.3f} on BOSSbase at that payload.")


def cnn_score(img):
    import torch
    model, ck = load_cnn(str(CKPT))
    with torch.no_grad():
        x = torch.from_numpy(img.astype(np.float32))[None, None]
        return float(model(x).item()), ck["threshold"]


st.title("LSB steganography & steganalysis")
st.markdown('<div class="note">Experimental detector, tested only on LSB replacement in '
            'grayscale 256×256 BOSSbase-style images. The key chooses pixel positions; '
            'it is <b>not</b> encryption.</div>', unsafe_allow_html=True)

example, hide, reveal, analyze = st.tabs(["Try an example", "Hide", "Reveal", "Analyze"])

with example:
    st.write("Pick a photo and a message size. The app hides **random data**, as in our "
             "experiments, then asks the detector about both versions.")
    c1, c2 = st.columns(2)
    name = c1.radio("Photo", list(EXAMPLES))
    size = c2.radio("Share of the pixels used", list(PAYLOADS), horizontal=True)
    if st.button("Hide and detect", type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego = hide_random(cover, PAYLOADS[size])
        with st.spinner("Asking the detector…"):
            results = [(cover, False, "Original"), (stego, True, "With hidden data")]
            for col, (img, is_stego, title) in zip(st.columns(2), results):
                col.image(img, caption=title, clamp=True)
                score, thr = cnn_score(img)
                col.metric("CNN says", verdict(score, thr))
                col.write(outcome(score, thr, is_stego).capitalize())
                col.caption(f"Score {score:+.2f}, threshold {thr:+.2f}")
        st.download_button("Download the image with hidden data", png_bytes(stego),
                           "example_stego.png", "image/png")
        st.caption("Upload it in the Analyze tab here, or in the other track's demo.")
    st.caption("These photos are not from BOSSbase, so mistakes are expected and shown as they "
               "are. The model was trained on full images (100 %): it often misses smaller messages. "
               "Gravel already looks like noise, which makes it hard.")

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
                st.caption("Send the PNG as a file: messaging apps recompress images, which "
                           "destroys the message.")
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

        crop = model_view(img)
        if crop is None:
            st.warning("The CNN needs an image of at least 256×256 pixels.")
        else:
            from src.gradcam import gradcam
            if crop.shape != img.shape:
                st.info("The CNN looks at the central 256×256 pixels, as in training.")
            with st.spinner("Asking the CNN…"):
                model, ck = load_cnn(str(CKPT))
                score, cam = gradcam(model, crop)
            c1, c2 = st.columns(2)
            c1.metric("CNN says", verdict(score, ck["threshold"]))
            c1.caption(f"Score {score:+.2f}, threshold {ck['threshold']:+.2f}")
            c1.caption(model_note())
            c2.image((cam * 255).astype(np.uint8), clamp=True,
                     caption="Grad-CAM: where the score comes from (not a map of the message)")
