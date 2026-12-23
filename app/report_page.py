"""The short Report tab of both demos. Numbers come from app/results.json only.

Shared, identical in both repositories.
"""
import io
import json
from pathlib import Path

import streamlit as st

from i18n import _, fill, french
from src.cv.spatial_view import bit_plane, noise_view
from src.demo import hide_random, load_example
from src.utils import pyplot

HERE = Path(__file__).resolve().parent
COLORS = {"formula": "#0b4f8a", "simple model": "#c1121f", "network": "#8a909c"}


def results():
    return json.loads((HERE / "results.json").read_text(encoding="utf-8"))


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=170)
    pyplot().close(fig)
    return buf.getvalue()


@st.cache_data  # the page reruns at every click in any tab
def detector_chart(rows, payload, in_french):
    """One bar per detector, starting at chance. The language is a cache key."""
    plt = pyplot()
    rows = sorted(rows, key=lambda r: r["auc"][payload])
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    for i, r in enumerate(rows):
        v = r["auc"][payload]
        ax.barh(i, max(v - 0.5, 0.002), left=0.5, height=0.55, color=COLORS[r["kind"]])
        ax.text(v + 0.008, i, fill("{v:.3f}", v=v), va="center", fontsize=9, color="#191919")
    ax.set_yticks(range(len(rows)), [_(r["name"]) for r in rows])
    ax.tick_params(length=0)
    ax.set_xlim(0.5, 1.06)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [fill("{v}", v=v) + ("\n" + _("chance") if v == 0.5 else "\n" + _("perfect") if v == 1 else "")
                   for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)])
    ax.spines["left"].set_visible(False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()], [_(k) for k in COLORS], loc="lower right")
    fig.tight_layout()
    return png(fig)


@st.cache_data
def duel_chart(duel, in_french):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(7.6, 3.1))
    steps = ["random", "surprised", "informed"]
    for name, v in duel.items():
        y = [v[s] for s in steps]
        color = COLORS["formula" if "Pairs" in name else "simple model"]  # as in the bars above
        ax.plot(range(3), y, color=color, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        for x, t in enumerate(y):
            ax.annotate(fill("{t:.3f}", t=t), (x, t), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=9, color="#191919")
        ax.annotate(_(name), (2, y[2]), textcoords="offset points", xytext=(14, -3), fontsize=9.5,
                    color="#191919")
    ax.set_xticks(range(3), [_("hidden at random"), _("hidden in texture,\ndetector surprised"),
                             _("hidden in texture,\ndetector knows it")])
    ax.set_xlim(-0.25, 2.75)
    ax.set_ylim(0.48, 1.03)
    ax.set_ylabel(_("test AUC"))
    ax.grid(axis="y")
    fig.tight_layout()
    return png(fig)


def show_report():
    data = results()
    st.header(_("The project in one page"))
    st.write(_("We hide data in the last bit of the pixels, where nobody can see it, and ask: **what must a "
             "detector be shown before it can see the invisible?** Aya looks at the image itself with "
             "filters and CNNs. Kaoutar reads statistics, block by block, with RNNs."))

    cover = load_example(HERE / "examples", "Brick wall")
    stego = hide_random(cover, 1.0)
    for col, img, text in zip(st.columns(4), (cover, stego, bit_plane(stego), noise_view(stego)),
                              (_("Clean photo"), _("With hidden data"), _("Its last bits only"),
                               _("After a filter: the noise that detectors read"))):
        col.image(img, caption=text, clamp=True, width="stretch")

    st.subheader(_("A formula from 2003 still beats our networks"))
    choice = st.radio(_("Share of the pixels used"), ["10 %", "50 %", "100 %"], horizontal=True,
                      key="report_payload")
    payload = choice.split()[0]
    st.image(detector_chart(data["detectors"], payload, french()))
    st.caption(_("AUC: the chance that a photo with hidden data gets a higher score than a clean one.")
               + " " + _(data["note"]))
    st.write(_("Sample Pairs Analysis knows exactly how the data was hidden, and needs no training. "
             "With another way of hiding it should fail, and a network could still learn. We have not "
             "tested that yet."))

    st.subheader(_("Hiding in texture fools a detector, until it learns the trick"))
    st.image(duel_chart(data["duel_10"], french()))
    st.caption(_("10 % of the pixels used. The predictions for the residual detector were written before "
               "the run. The Sample Pairs run was added later, as a check."))

    st.subheader(_("Where is the data?"))
    st.table({_("Method"): [_(r["name"]) for r in data["where"]],
              _("Pixel F1 (1 = perfect)"): [fill("{v:.3f}", v=r["f1"]) for r in data["where"]],
              _("Clean pixels wrongly marked"): [fill("{v:.1%}", v=r["false_marks"]) for r in data["where"]]})

    st.subheader(_("Limits"))
    st.markdown(_("- The networks had one short training run. The full runs, with 3 seeds, are still to come.\n"
                "- One way of hiding (LSB replacement), one set of 2,000 grayscale photos.\n"
                "- The networks for maps are adapted from Fals-Unet (El Biach et al., 2021)."))
    st.markdown(_("Code and details: [CNN track, Aya](https://github.com/Aya04LA/stego-cnn) · "
                "[RNN track, Kaoutar](https://github.com/K40ut4r/stego-rnn)"))
