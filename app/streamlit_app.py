"""Demo app, CNN side.

    streamlit run app/streamlit_app.py

Tabs: How it works (live explainer), Report (the project in one page), Try an example, Where is it? (maps of the hidden data), Edited photo? (edited regions),
Hide, Reveal, Analyze (LSB plane, KV residual, maps, CNN score + Grad-CAM).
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
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from src.cv.spatial import bit_plane, local_variance  # noqa: E402
from src.filters import KV, residual  # noqa: E402
from src.cv.sample_pairs import MAP_THRESHOLD, usage, usage_map  # noqa: E402
from src.demo import (EXAMPLES, PAYLOADS, found, hide_in_area, hide_random, load_card,  # noqa: E402
                      load_example, model_view, outcome, outline, read_photo, tint, verdict)
from src.edits import make_edit  # noqa: E402
from src.stego import capacity, decode, encode  # noqa: E402
import texts  # noqa: E402,F401  (adds this site's own sentences to the French texts)
from i18n import _, choice_names, choose_language, fill, french  # noqa: E402

CKPT = Path(os.environ.get("STEGO_CNN_CKPT") or ROOT / "models" / "cnn.pt")
CARD = load_card(ROOT / "models" / "card.json")
LOCALIZER, EDITS = ROOT / "models" / "localizer.pt", ROOT / "models" / "edits.pt"
AREAS = {"Small": 64, "Medium": 112, "Large": 160, "Hide nothing": 0}
EDIT_PHOTOS = {"Coffee": "coffee.png", "Cat": "cat.png", "Brick wall": "brick.png"}
EDIT_KINDS = {"Paste from another photo": "splice", "Copy a part of the photo": "copy-move",
              "Erase a part": "removal"}

st.set_page_config(page_title="LSB Stego · CNN", layout="wide")

# System font, size-specific tracking, instant press feedback, reduced-motion /
# reduced-transparency fallbacks.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&display=swap');
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button,
.stApp [data-testid="stMetricValue"], .stApp [data-testid="stCaptionContainer"] {
  font-family: Literata, Georgia, serif; }
.st-key-lang { display: flex; justify-content: flex-end; }
.block-container { max-width: 1180px; padding-top: 3.2rem; }
h1 { font-size: clamp(2rem, 4vw, 3rem) !important; letter-spacing: -0.02em; line-height: 1.05; font-weight: 600; }
h2, h3 { letter-spacing: -0.012em; line-height: 1.15; font-weight: 600; }
p, li, label { line-height: 1.5; }
.stTabs [data-baseweb="tab-list"] { gap: 1.4rem; }
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem; }
[data-testid="stImage"], [data-testid="stImage"] > div { width: 100%; }
[data-testid="stImage"] img { width: 100% !important; border-radius: 4px; }
[data-testid="stMetricValue"] { font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; }
.stButton > button, .stDownloadButton > button {
  border-radius: 8px; min-height: 44px; transition: transform 100ms ease-out;
}
.stButton > button:active, .stDownloadButton > button:active { transform: scale(0.97); }
.note { padding: .7rem 1rem; border-radius: 8px; background: #f4f4f2; color: #10131a; }
@media (prefers-reduced-motion: reduce) {
  .stButton > button, .stDownloadButton > button { transition: none; }
  .stButton > button:active, .stDownloadButton > button:active { transform: none; }
}
@media (prefers-contrast: more) { .note { border: 2px solid #10131a; } }
</style>
""", unsafe_allow_html=True)


PHOTOS = ["png", "pgm", "bmp", "tif", "tiff", "jpg", "jpeg"]
PHOTO_LIMIT = 13_000_000  # pixels: a 12-megapixel phone photo fits; larger ones use too much memory
OVERHEAD = 12  # bytes added to each message: 8 before it, and a 4-byte check after it
MIN_PIXELS = 200  # those need 96 bits
# The brick wall comes first: on the photographer the detector starts with a false alarm.
CLEARLY_USED = 0.1  # Sample Pairs share from which we speak of hidden data; clean examples stay under 0.07
EXAMPLE_ORDER = ["Brick wall", "Photographer", "Gravel (hard case)"]
VERDICTS = {"cover": "clean", "stego": "hidden data"}  # plain words for the usual terms
KEY = 42  # fixed: it spreads the message over the photo, and both tabs must agree on it


def upload(label, key, types, note="Converted to grayscale."):
    """File picker that returns a grayscale array, or None with a message if it cannot be read."""
    f = st.file_uploader(label, type=types, key=key)
    if f is None:
        return None
    try:
        img, converted = read_photo(f)
    except ValueError as e:
        st.error(_(str(e)))
        return None
    if img.size > PHOTO_LIMIT:
        st.error(_("This image is too large. Use one of 12 megapixels at most."))
        return None
    if converted:
        st.info(_(note))
    return img


@st.cache_data(max_entries=8, show_spinner=False)  # the page reruns at every click in any tab
def reveal_message(img):
    return decode(img, KEY)


def is_jpeg(key):
    """Was the file chosen in this picker a JPEG?"""
    name = getattr(st.session_state.get(key), "name", "")
    return name.lower().endswith((".jpg", ".jpeg"))


def show_map(col, title, img, strength, truth, marked):
    """One map: the photo tinted red where the method points, the true area outlined in blue."""
    col.image(outline(tint(img, strength), truth), caption=title, width="stretch")
    hit, extra = found(truth, marked)
    if truth.any():
        col.write(fill("Found **{hit:.0%}** of the area. Wrongly marked **{extra:.0%}** of the rest.",
                       hit=hit, extra=extra))
    else:
        col.write(fill("Nothing is hidden. Wrongly marked **{extra:.0%}** of the photo.", extra=extra))


def show_page(page):
    if hasattr(st, "iframe"):
        st.iframe(page, height=860)
    else:  # older Streamlit
        from streamlit.components.v1 import html
        html(page, height=860, scrolling=True)


def reading(cnn_flags, share, too_textured):
    """One sentence on what the two answers mean together. ``share`` comes from Sample Pairs."""
    if too_textured:
        return ("This photo looks like noise almost everywhere, so Sample Pairs Analysis cannot "
                "be trusted on it.")
    if cnn_flags and share < CLEARLY_USED:
        return ("**The two methods disagree.** Sample Pairs Analysis made fewer mistakes in our tests, so "
                "this is probably a false alarm of the CNN, or a very small message.")
    if share >= CLEARLY_USED and not cnn_flags:
        return ("**The two methods disagree.** Sample Pairs Analysis made fewer mistakes in our tests, so "
                "this photo may well carry hidden data that the CNN missed.")
    if cnn_flags:
        return "**The two methods agree:** this photo probably carries hidden data."
    return "Neither method sees anything. **This does not prove that nothing is hidden:** small messages escape both."


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource
def load_cnn(path):
    import torch
    from src.models.cnn import build_model
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_model(ck["model"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@st.cache_resource
def load_map_model(path):
    from src.localize import load_localizer
    return load_localizer(path)


def edit_check(img):
    """(probability per pixel, image score, checkpoint) from the edited-photo network."""
    from src.localize import image_scores, probability_map
    model, ck = load_map_model(str(EDITS))
    prob = probability_map(model, img)
    return prob, float(image_scores(prob[None])[0]), ck


def model_note():
    c = CARD
    return fill("{name}. **Preliminary**: {run}, trained on {trained_on}. Test AUC {auc:.3f} on "
                "BOSSbase at that payload.", name=_(c["name"]), run=_(c["run"]),
                trained_on=_(c["trained_on"]), auc=c["test_auc"])


def cnn_score(img):
    import torch
    model, ck = load_cnn(str(CKPT))
    with torch.no_grad():
        x = torch.from_numpy(img.astype(np.float32))[None, None]
        return float(model(x).item()), ck["threshold"]


def says(col, score, thr):
    """The detector's answer in plain words, and what the numbers under it mean."""
    col.metric(fill("{model} says", model="CNN"), _(VERDICTS[verdict(score, thr)]))


def score_note(col, score, thr):
    col.caption(fill("Score {score:+.2f}, threshold {thr:+.2f}", score=score, thr=thr) + ". "
                + _("At the threshold or above, the answer is “hidden data”. The score is not a probability."))


choose_language()
st.query_params["lang"] = "fr" if french() else "en"  # so a reload or a shared link keeps the language
st.title(_("Hidden data in photos: Aya’s detectors"))
st.write(_("A photo can carry a message that nobody can see. This site hides one, then asks detectors to "
           "find it: the networks that Aya built, and a formula from 2003 that Kaoutar programmed. "
           "**So far, the formula wins.**"))

names = ["Try an example", "Where is it?", "Edited photo?", "Hide", "Reveal", "Analyze",
         "How it works", "Report"]
if not EDITS.exists():  # the tab appears once its network is trained
    names.remove("Edited photo?")
tabs = dict(zip(names, st.tabs([_(n) for n in names])))
example, where, hide, reveal, analyze, how, report = (tabs[n] for n in names if n != "Edited photo?")

with example:
    st.write(_("Pick a photo and a message size. The app hides **random data**, as in our "
             "experiments, then asks the detector about both versions."))
    c1, c2 = st.columns(2)
    name = c1.radio(_("Photo"), EXAMPLE_ORDER, key="photo", format_func=choice_names())
    size = c2.radio(_("Share of the pixels used"), list(PAYLOADS), horizontal=True)
    if st.button(_("Hide and detect"), type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego = hide_random(cover, PAYLOADS[size])
        with st.spinner(_("Asking the detector…")):
            results = [(cover, False, _("Original")), (stego, True, _("With hidden data"))]
            for col, (img, is_stego, title) in zip(st.columns(2), results):
                col.image(img, caption=title, clamp=True, width="stretch")
                score, thr = cnn_score(img)
                says(col, score, thr)
                col.write(_(outcome(score, thr, is_stego).capitalize()))
                score_note(col, score, thr)
        st.download_button(_("Download the image with hidden data"), png_bytes(stego),
                           "example_stego.png", "image/png", on_click="ignore")
        st.caption(_("Upload it in the Analyze tab here, or in the other track's demo."))
    st.caption(_("These photos are not from BOSSbase, so mistakes are expected and shown as they "
               "are. The model was trained on full images (100 %): it often misses smaller messages. "
               "Gravel already looks like noise, which makes it hard."))
    st.caption(_("On the photographer, the detector raises a false alarm on the original too."))

with where:
    st.write(_("The app hides random data in **one square** of the photo. The methods below do not know "
             "where: they get only the changed photo."))
    c1, c2 = st.columns(2)
    name = c1.radio(_("Photo"), EXAMPLE_ORDER, key="where_photo", format_func=choice_names())
    side = AREAS[c2.radio(_("Size of the area"), list(AREAS), index=1, horizontal=True, key="area",
                          format_func=choice_names())]
    if st.button(_("Hide and find"), type="primary"):
        cover = load_example(ROOT / "app" / "examples", name)
        stego, area = hide_in_area(cover, side)
        c1, c2 = st.columns(2)
        c1.image(stego, caption=_("What the methods see"), clamp=True, width="stretch")
        c2.image(outline(tint(cover, cover != stego), area),
                 caption=_("The truth: changed pixels (red), about half of the area (blue)") if side
                 else _("The truth: nothing is hidden"), width="stretch")
        share, reliable = usage_map(stego, with_reliable=True)
        from src.localize import probability_map
        with st.spinner(_("Looking for the area…")):
            model, ck = load_map_model(str(LOCALIZER))
            prob = probability_map(model, stego)
        c1, c2 = st.columns(2)
        show_map(c1, _("FalsUNetLite, our network"), stego, prob * (prob >= ck["threshold"]), area,
                 prob >= ck["threshold"])
        show_map(c2, _("Sample Pairs Analysis, a formula from 2003"), stego,
                 share * (share >= MAP_THRESHOLD), area, share >= MAP_THRESHOLD)
        if reliable.mean() < 0.5:
            st.warning(_("This photo looks like noise almost everywhere, so Sample Pairs Analysis cannot "
                       "be trusted on it."))
    st.caption(_("Red: where the method points. Blue: the true area. The network is adapted from the "
               "encoder-decoder idea of Fals-Unet (El Biach et al., 2021)."))


def edited_tab():
    st.write(_("Was this photo edited, and where? The network learned from edits that we made "
             "ourselves on BOSSbase photos: pasted, copied and erased regions."))
    c1, c2 = st.columns(2)
    name = c1.radio(_("Photo"), list(EDIT_PHOTOS), key="edit_photo", format_func=choice_names())
    kind = c2.radio(_("Edit"), list(EDIT_KINDS), key="edit_kind", format_func=choice_names())
    if st.button(_("Edit and check"), type="primary"):
        photos = {k: load_example(ROOT / "app" / "examples", k, EDIT_PHOTOS) for k in EDIT_PHOTOS}
        donor = next(v for k, v in photos.items() if k != name)
        changed, area = make_edit(photos[name], donor, EDIT_KINDS[kind], np.random.default_rng(3))
        with st.spinner(_("Checking both versions…")):
            for col, img, truth, title in zip(st.columns(2), (photos[name], changed), (None, area),
                                              (_("Original"), _("Edited"))):
                prob, score, ck = edit_check(img)
                flagged, marked = score >= ck["image_threshold"], prob >= ck["threshold"]
                col.image(img, caption=title, clamp=True, width="stretch")
                col.metric(_("Network says"), _("edited") if flagged else _("no edit found"))
                right = flagged == (truth is not None)
                col.write(_("Correct") if right else (_("Wrong: edit missed") if truth is not None
                                                   else _("Wrong: false alarm")))
                if truth is None:
                    col.image(tint(img, prob * marked), caption=_("Where the network points (red)"), width="stretch")
                    col.write(fill("Wrongly marked **{extra:.0%}** of the photo.", extra=marked.mean()))
                else:
                    show_map(col, _("Where the network points (red), true edit (blue)"), img,
                             prob * marked, truth, marked)
    st.divider()
    img = upload(_("Or check your own photo"), "edit_up", PHOTOS)
    if img is not None:
        if max(img.shape) > 1024:
            st.info(_("Only the central part, up to 1024×1024 pixels, is checked."))
            h, w = img.shape
            t, l = max(h - 1024, 0) // 2, max(w - 1024, 0) // 2
            img = img[t:t + 1024, l:l + 1024]
        with st.spinner(_("Checking the photo…")):
            prob, score, ck = edit_check(img)
        marked = prob >= ck["threshold"]
        st.metric(_("Network says"), _("traces of editing") if score >= ck["image_threshold"]
                  else _("no edit found"))
        c1, c2 = st.columns(2)
        c1.image(img, caption=_("Photo"), clamp=True, width="stretch")
        c2.image(tint(img, prob * marked), caption=_("Where the network points (red)"), width="stretch")
    st.caption(_("A study tool, not proof. It knows only simple edits, in grayscale. It can miss photos "
               "that were resized, sent by a messaging app or changed by AI, and it can accuse clean ones."))


if EDITS.exists():
    with tabs["Edited photo?"]:
        edited_tab()

with hide:
    st.caption(_("The message is **not** encrypted: anyone with this site can read it."))
    msg = st.text_area(_("Message"))
    img = upload(_("Cover image"), "hide_up", PHOTOS)
    if img is not None:
        if img.size < MIN_PIXELS:
            st.error(_("This image is too small to hold a message."))
        else:
            st.caption(fill("Capacity: {n:,} bytes", n=capacity(img)).replace(",", " " if french() else ","))
        if img.size >= MIN_PIXELS and st.button(_("Hide message")):
            try:
                out = encode(img, msg.encode("utf-8"), KEY) if msg else None
            except ValueError as e:
                st.error(_(str(e)))
                out = None
            if not msg:
                st.warning(_("Write a message first."))
            if out is not None:
                c1, c2 = st.columns(2)
                c1.image(img, caption=_("Before"), clamp=True, width="stretch")
                c2.image(out, caption=_("After: the message is inside"), clamp=True, width="stretch")
                used = (len(msg.encode("utf-8")) + OVERHEAD) * 8 / img.size
                st.write(fill("This message uses **{v:.2%}** of the pixels.", v=used))
                if used < min(PAYLOADS.values()):
                    st.info(_("Our detectors were tested on photos where at least 10 % of the pixels are used. "
                              "Expect them to miss a message this small."))
                st.caption(_("Send the PNG as a file: messaging apps recompress images, which "
                           "destroys the message."))
                st.download_button(_("Download stego PNG"), png_bytes(out), "stego.png", "image/png",
                                   on_click="ignore")

with reveal:
    img = upload(_("Stego PNG"), "rev_up", ["png"],
                 "Image was not grayscale; converted, which may destroy the message.")
    if img is not None:
        result = reveal_message(img) if img.size >= MIN_PIXELS else None
        if result is None:  # never `if not result`: b"" is a valid empty message
            st.error(_("No message hidden with this app was found."))
        else:
            st.success(fill("Found {n} bytes.", n=len(result)))
            st.code(result.decode("utf-8", errors="replace") or _("(empty message)"))

with analyze:
    st.caption(_("PNG files keep hidden data. JPEG compression destroys it."))
    img = upload(_("Image to analyze"), "an_up", PHOTOS)
    if img is not None:
        if is_jpeg("an_up"):
            st.warning(_("This is a JPEG, so data hidden our way cannot have survived in it. If a detector "
                         "answers “hidden data” below, it is a false alarm."))
        crop = model_view(img)
        if crop is not None and crop.shape != img.shape:
            st.info(_("Everything below looks at the central 256×256 pixels, the size used in training."))
            img = crop  # the rest of a large photo is not needed
        res = np.abs(residual(img, KV))
        c1, c2, c3 = st.columns(3)
        c1.image(img, caption=_("The image"), clamp=True, width="stretch")
        c2.image(bit_plane(img), caption=_("Last bits only"), clamp=True, width="stretch")
        c3.image(np.clip(res * 40, 0, 255).astype(np.uint8), caption=_("After the KV filter (×40)"), clamp=True, width="stretch")
        st.caption(fill("Median local variance (texture): {v:.1f}", v=np.median(local_variance(img)))
                   + ". " + _("The more texture, the harder it is to see hidden data. The KV filter removes the "
                              "picture and keeps the noise. The CNN starts with filters of this kind."))

        if crop is None:
            st.warning(fill("The {model} needs an image of at least 256×256 pixels.", model="CNN"))
        else:
            from src.gradcam import gradcam
            with st.spinner(_("Asking the CNN…")):
                model, ck = load_cnn(str(CKPT))
                score, cam = gradcam(model, crop)
            um, reliable = usage_map(crop, with_reliable=True)
            share = min(max(usage(crop), 0), 1)
            c1, c2 = st.columns(2)
            says(c1, score, ck["threshold"])
            score_note(c1, score, ck["threshold"])
            if CKPT == ROOT / "models" / "cnn.pt":
                c1.caption(model_note())
            c2.metric(_("Sample Pairs Analysis: estimated share of pixels used"), fill("{v:.0%}", v=share))
            c2.caption(_("On a clean photo this is often a few percent, not exactly 0."))
            st.write(_(reading(score >= ck["threshold"], share, reliable.mean() < 0.5)))
            st.caption(_("The CNN learned from BOSSbase photos only. On other photos, and on photos that "
                       "were once JPEG files, false alarms are common."))
            c1, c2 = st.columns(2)
            c1.image(tint(crop, um * (um >= MAP_THRESHOLD)), caption=_("Where data seems to be (red)"), width="stretch")
            c2.image(tint(crop, ~reliable, color=(120, 120, 120)),
                     caption=_("Too textured for this test (gray)"), width="stretch")
            c2.image((cam * 255).astype(np.uint8), clamp=True,
                     caption=_("Grad-CAM: where the score comes from (not a map of the message)"), width="stretch")

with how:
    page = "how_it_works_fr.html" if french() else "how_it_works.html"
    show_page((ROOT / "app" / page).read_text(encoding="utf-8"))

with report:
    from report_page import show_report
    show_report()

st.divider()
st.caption(_("Experimental detectors, tested only on data hidden by replacing the last bit (LSB) of grayscale "
             "256×256 photos from BOSSbase."))
