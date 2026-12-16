"""Regression tests for the analyzer using the same checkpoint as the app."""
from unittest.mock import patch

import numpy as np
from PIL import Image

from analysis_tools import explain, _spatial_signal
from hub_source import PUBLIC_REPO
from model import ROOT, LOCAL, load_model, predict


def test_explanations():
    net = load_model("" if LOCAL.is_file() else PUBLIC_REPO)
    image = Image.open(ROOT / "assets/patch1.png").convert("RGB")
    original = predict(net, [image])[0]
    for skip in range(5):
        calls = []

        def signal(values):
            calls.append(values.shape)
            return len(calls) > skip and _spatial_signal(values)

        with patch("analysis_tools._spatial_signal", side_effect=signal):
            scores, overlay, method = explain(net, image)
        np.testing.assert_allclose(scores, original, atol=1e-6)
        assert (overlay is None) == (skip == 4)
        if skip >= 3:
            assert method == "Occlusion sensitivity"
        print(skip, method, calls, "overlay", overlay is not None)
    assert not _spatial_signal(np.ones((8, 8)))
    assert not _spatial_signal(np.zeros((8, 8)))
    assert all(param.grad is None for param in net.parameters())


if __name__ == "__main__":
    test_explanations()
