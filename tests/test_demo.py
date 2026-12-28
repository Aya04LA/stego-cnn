"""The shipped model and the example tab of the demo."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.demo import (EXAMPLES, PAYLOADS, found, hide_in_area, hide_random, load_card, load_example,
                      model_view, outcome, read_photo, verdict)
from src.stego import decode, message_length
from src.utils import finished_run, make_run_dir

ROOT = Path(__file__).resolve().parents[1]
CARD = load_card(ROOT / "models" / "card.json")


def test_card_describes_the_shipped_file():
    data = (ROOT / "models" / CARD["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == CARD["sha256"]
    assert CARD["status"] == "preliminary"


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_examples_hide_and_reveal(name):
    cover = load_example(ROOT / "app" / "examples", name)
    assert cover.shape == (256, 256)
    for p in PAYLOADS.values():
        stego = hide_random(cover, p)
        assert len(decode(stego, 42)) == message_length(cover, p)
        assert np.abs(stego.astype(int) - cover).max() == 1


def test_model_view_and_outcomes():
    assert model_view(np.zeros((300, 5000), np.uint8)).shape == (256, 256)
    assert model_view(np.zeros((255, 400), np.uint8)) is None
    assert verdict(1.0, 1.0) == "stego" and verdict(0.9, 1.0) == "cover"
    assert outcome(2, 1, True).startswith("correct") and outcome(0, 1, False).startswith("correct")
    assert outcome(0, 1, True) == "wrong: message missed"
    assert outcome(2, 1, False) == "wrong: false alarm"


def test_shipped_model_reads_the_brick_wall():
    """Same scores as on Colab, up to rounding: clean is 17.39 below the threshold."""
    cover = load_example(ROOT / "app" / "examples", "Brick wall")
    import torch
    from src.models.cnn import build_model
    ck = torch.load(ROOT / "models" / CARD["file"], map_location="cpu")
    model = build_model(ck["model"])
    model.load_state_dict(ck["state"])
    model.eval()
    x = np.stack([cover, hide_random(cover, 1.0)]).astype(np.float32)[:, None]
    with torch.no_grad():
        clean, full = model(torch.from_numpy(x)).tolist()
    thr = ck["threshold"]
    assert clean - thr == pytest.approx(-17.39, abs=0.05)
    assert clean < thr <= full

    from src.gradcam import gradcam
    score, cam = gradcam(model, hide_random(cover, 1.0))
    assert score == pytest.approx(full, abs=0.01)
    assert cam.shape == (256, 256) and cam.min() >= 0 and cam.max() == 1


def site(lang="English"):
    """The app, opened in one language."""
    st_test = pytest.importorskip("streamlit.testing.v1")
    app = st_test.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    app.run()
    app.radio(key="lang").set_value(lang).run()
    assert not app.exception
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception



def test_app_example_button():
    app = site()
    assert not app.exception
    app.radio(key="photo").set_value("Brick wall")
    next(b for b in app.button if b.label == "Hide and detect").click().run()
    assert not app.exception
    says = [m.value for m in app.metric if m.label.endswith("says")]
    assert says == ["clean", "hidden data"]


def test_uploads_that_cannot_be_used_are_refused():
    import io
    from PIL import Image

    def png(im, **kw):
        b = io.BytesIO()
        im.save(b, "PNG", **kw)
        return io.BytesIO(b.getvalue())

    gray = np.random.default_rng(0).integers(0, 255, (20, 30), np.uint8)
    img, converted = read_photo(png(Image.fromarray(gray)))
    assert np.array_equal(img, gray) and not converted
    rgb, converted = read_photo(png(Image.fromarray(np.stack([gray] * 3, -1))))
    assert np.array_equal(rgb, gray) and converted
    bad = [io.BytesIO(b"not an image"), io.BytesIO(b""), io.BytesIO(png(Image.fromarray(gray)).getvalue()[:60]),
           png(Image.fromarray(gray.astype(np.uint16) * 257)), png(Image.new("L", (14000, 14000)))]
    for f in bad:  # a 16-bit photo would silently turn white
        with pytest.raises(ValueError, match="image"):
            read_photo(f)


def test_hide_in_area_and_found():
    img = load_example(ROOT / "app" / "examples", "Brick wall")
    stego, area = hide_in_area(img, 112)
    assert area.sum() == 112 * 112 and not (stego != img)[~area].any()
    assert (stego != img)[area].mean() == pytest.approx(0.5, abs=0.03)
    same, none = hide_in_area(img, 0)
    assert np.array_equal(same, img) and not none.any()
    assert found(area, area) == (1.0, 0.0) and found(area, ~area) == (0.0, 1.0)


def test_finished_run_is_kept_only_if_nothing_changed(tmp_path):
    splits = tmp_path / "splits.csv"
    splits.write_text("source_id,split\na,train\n")
    cfg = {"epochs": 2}
    args = (str(tmp_path), "m", cfg, 0, str(splits))
    assert finished_run(*args) is None
    run = make_run_dir(str(tmp_path), "m", cfg, 0, str(splits))
    assert finished_run(*args) is None  # started, not finished
    (run / "metrics.csv").write_text("val_auc\n0.5\n")
    assert finished_run(*args) is not None
    assert finished_run(*args, tested=True) is None  # no test scores yet
    assert finished_run(str(tmp_path), "m", {"epochs": 3}, 0, str(splits)) is None
    splits.write_text("source_id,split\na,test\n")
    assert finished_run(*args) is None


def test_app_reveals_what_it_hid_and_survives_a_bad_file(monkeypatch):
    """One tab with a problem must not empty the others, and no tab asks for a key."""
    pytest.importorskip("streamlit.testing.v1")
    import io
    import streamlit as st
    from PIL import Image
    photo = load_example(ROOT / "app" / "examples", "Brick wall")
    b = io.BytesIO()
    Image.fromarray(photo).save(b, "PNG")
    files, saved = {"hide_up": b.getvalue(), "an_up": b.getvalue()}, []
    monkeypatch.setattr(st, "file_uploader",
                        lambda *a, key=None, **k: io.BytesIO(files[key]) if key in files else None)
    monkeypatch.setattr(st, "download_button", lambda label, data, *a, **k: saved.append(data))
    app = site()
    assert not app.text_input
    app.text_area[0].set_value("bonjour \u00e9t\u00e9").run()
    next(x for x in app.button if x.label == "Hide message").click().run()
    files["rev_up"], files["hide_up"] = saved[-1], b"broken"
    app.run()
    assert not app.exception
    assert any(c.value == "bonjour \u00e9t\u00e9" for c in app.code)
    assert any("could not be read" in e.value for e in app.error)
    assert any(m.label.endswith("says") for m in app.metric)


def test_app_where_tab():
    app = site()
    app.radio(key="where_photo").set_value("Brick wall")
    next(b for b in app.button if b.label == "Hide and find").click().run()
    assert not app.exception
    assert sum("of the area" in m.value for m in app.markdown) == 2
    next(x for x in app.radio if x.label == "Size of the area").set_value("Hide nothing")
    next(b for b in app.button if b.label == "Hide and find").click().run()
    assert not app.exception
    assert sum("Nothing is hidden" in m.value for m in app.markdown) == 2


def test_app_edited_tab():
    if not (ROOT / "models" / "edits.pt").exists():
        pytest.skip("the edited-photo network is not trained yet")
    app = site()
    next(b for b in app.button if b.label == "Edit and check").click().run()
    assert not app.exception
    assert [m.label for m in app.metric] == ["Network says"] * 2


def test_report_page_numbers_match_the_readme():
    """The site and the README must not tell two different stories."""
    import json
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    d = json.loads((ROOT / "app" / "results.json").read_text(encoding="utf-8"))
    rows = {r["name"].split(" (")[0].split(" on ")[0]: r["auc"] for r in d["detectors"]}
    checked = 0
    for line in readme.splitlines():
        cells = [c.strip(" *") for c in line.strip("|").split("|")]
        for name, auc in rows.items():
            if len(cells) == 5 and "%" not in line and cells[0].startswith(name.split(" + ")[0]) and cells[1][:1].isdigit():
                assert [float(c) for c in cells[1:4]] == [auc["100"], auc["50"], auc["10"]], name
                checked += 1
    assert checked >= 4

    def row(start):
        return next([c.strip(" *") for c in l.strip("|").split("|")] for l in readme.splitlines() if l.startswith("| " + start))

    for r, start in zip(d["where"], ("Sample Pairs Analysis in a sliding", "FalsUNetLite", "DilatedLocalizer")):
        cells = row(start)
        assert (float(cells[1]), float(cells[3].rstrip(" %"))) == (r["f1"], round(100 * r["false_marks"], 1)), start
    residual, pairs = d["duel_10"]["Residual statistics"], d["duel_10"]["Sample Pairs Analysis"]
    assert [float(row(s)[1]) for s in ("1. Random", "2. Hiding", "4. Hunter")] == [
        residual["random"], residual["surprised"], residual["informed"]]
    assert [float(c) for c in row("Whole image")[1:3]] == [pairs["random"], pairs["surprised"]]
    assert float(row("Textured quarter")[2]) == pairs["informed"]


def test_app_report_tab():
    app = site()
    app.radio(key="report_payload").set_value("100 %").run()
    assert not app.exception
    assert any("one page" in h.value for h in app.header)


def test_public_explainer_has_no_private_notes():
    for name, numbers in (("how_it_works.html", ("0.953", "0.788")), ("how_it_works_fr.html", ("0,953", "0,788"))):
        page = (ROOT / "app" / name).read_text(encoding="utf-8")
        assert all(n in page for n in numbers)
        for private in ("Questions the professor", "10-minute talk", "AI tools", "Avez-vous", "outils d’IA"):
            assert private not in page


def everything(app):
    """Every text on the page, the choices included."""
    kinds = ("markdown", "caption", "metric", "button", "radio", "header", "subheader", "title", "info",
             "warning", "error", "success", "tabs", "text_area")
    out = []
    for kind in kinds:
        for x in getattr(app, kind):
            out += [str(getattr(x, a)) for a in ("label", "value", "body") if getattr(x, a, None) is not None]
            out += [str(o) for o in getattr(x, "options", [])]
    return [t for t in out if "<style>" not in t]


def test_french_site_has_no_english_left(monkeypatch):
    """Use every tab in French, then look for English words and decimal points."""
    import io
    import re
    pytest.importorskip("streamlit.testing.v1")
    import streamlit as st
    photo = (ROOT / "app" / "examples" / "brick.png").read_bytes()
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **k: io.BytesIO(photo)
                        if key in ("hide_up", "an_up", "rev_up") else None)
    app = site("Français")
    app.text_area[0].set_value("test").run()
    seen = everything(app)
    for label in ("Cacher et détecter", "Cacher et chercher", "Cacher le message"):
        click(app, label)
        seen += everything(app)
    app.radio(key="area").set_value("Hide nothing").run()
    click(app, "Cacher et chercher")
    seen += everything(app)
    keys = ("Brick wall", "Photographer", "Gravel (hard case)", "Medium", "Hide nothing", "English")
    words = r"\b(the|and|with|photo of|this|says|found|wrong|hide|where|pixels? used|threshold|network|clean)\b"
    left = {t for t in seen if t not in keys and re.search(words, t, re.I)}
    assert not left
    assert not {t for t in seen if re.search(r"\d\.\d", t)}


def test_every_translation_keeps_its_values():
    import string
    import sys
    sys.path.insert(0, str(ROOT / "app"))
    pytest.importorskip("streamlit")
    from i18n import FR
    import texts  # noqa: F401  (this site's own sentences)
    fields = lambda t: sorted(f"{n}:{spec}" for _, n, spec, _ in string.Formatter().parse(t) if n)
    for en, fr in FR.items():
        assert fields(en) == fields(fr), en


def test_link_can_choose_english():
    st_test = pytest.importorskip("streamlit.testing.v1")
    app = st_test.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    app.query_params["lang"] = "en"
    app.run()
    assert app.radio(key="lang").value == "English" and "Hidden data" in app.title[0].value


def test_language_stays_in_the_link():
    app = site("English")
    assert "en" in app.query_params["lang"]
    app.radio(key="lang").set_value("Français").run()
    assert "fr" in app.query_params["lang"]


def test_app_says_when_a_message_is_empty_or_too_small_to_notice(monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    import io
    import streamlit as st
    photo = (ROOT / "app" / "examples" / "brick.png").read_bytes()
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **k: io.BytesIO(photo) if key == "hide_up" else None)
    app = site()
    click(app, "Hide message")
    assert any("Write a message first" in w.value for w in app.warning)
    app.text_area[0].set_value("hello").run()
    click(app, "Hide message")
    assert not app.warning
    assert any("0.21%" in m.value for m in app.markdown)  # (5 + 12) x 8 bits in 65,536 pixels
    assert any("miss a message this small" in i.value for i in app.info)


def test_analyze_explains_two_answers_that_disagree(monkeypatch):
    """The CNN raises a false alarm on the clean coffee photo; Sample Pairs does not."""
    pytest.importorskip("streamlit.testing.v1")
    import io
    import streamlit as st
    files = {}
    monkeypatch.setattr(st, "file_uploader", lambda *a, key=None, **k: io.BytesIO(files[key]) if key in files else None)
    for photo, sentence in (("coffee.png", "disagree"), ("brick.png", "does not prove")):
        files["an_up"] = (ROOT / "app" / "examples" / photo).read_bytes()
        assert any(sentence in m.value for m in site().markdown), photo
