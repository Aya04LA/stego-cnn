"""The shipped model and the example tab of the demo."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.demo import (EXAMPLES, PAYLOADS, hide_random, load_card, load_example, model_view,
                      outcome, verdict)
from src.stego import decode, message_length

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


def test_app_example_button():
    st_test = pytest.importorskip("streamlit.testing.v1")
    app = st_test.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    app.radio[0].set_value("Brick wall")
    app.button[0].click().run()
    assert not app.exception
    says = [m.value for m in app.metric if m.label.endswith("says")]
    assert says == ["cover", "stego"]
