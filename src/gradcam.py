"""Grad-CAM for the CNN detectors (used by the demo).

Uses the output of ``model.first`` (full resolution) so the map is aligned
with pixels. It shows which regions influenced the score, not where the message is.
Works for A1 and A2 (both expose ``first``).
"""
import threading

import numpy as np
import torch
import torch.nn.functional as F


# The demo shares one model between its visitors. The hooks below sit on that model, so two
# calls at the same time would read each other's activations.
_one_at_a_time = threading.Lock()


def gradcam(model, img, layer=None):
    """Return (score, heatmap in [0,1] with img's shape)."""
    with _one_at_a_time:
        return _gradcam(model, img, layer)


def _gradcam(model, img, layer):
    model.eval()
    layer = layer or model.first
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        x = torch.from_numpy(np.asarray(img, np.float32))[None, None]
        x = x.to(next(model.parameters()).device).requires_grad_(True)
        score = model(x)
        model.zero_grad()
        score.sum().backward()
        a, g = acts["a"], grads["g"]
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape, mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return float(score.item()), cam
    finally:
        h1.remove()
        h2.remove()
