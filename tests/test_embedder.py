import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rpicam.embedder import Embedder, preprocess

MODEL = Path("models/embedder.onnx")


def test_preprocess_shape_and_norm():
    x = preprocess(np.full((50, 80, 3), 255, np.uint8))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, :, 0, 0], [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225], atol=1e-3)


def test_preprocess_converts_bgr_to_rgb():
    img = np.zeros((10, 10, 3), np.uint8)
    img[..., 0] = 255  # BGR'de mavi
    x = preprocess(img)
    assert x[0, 2, 5, 5] > 2 and x[0, 0, 5, 5] < 0  # RGB'de B kanali (2) yuksek, R (0) dusuk


def test_importing_embedder_does_not_need_onnxruntime():
    assert Embedder is not None  # onnxruntime yalnizca Embedder() olusturulunca import edilir


@pytest.mark.skipif(
    not MODEL.exists() or importlib.util.find_spec("onnxruntime") is None, reason="model ya da onnxruntime yok"
)
def test_embed_is_unit_and_stable():
    e = Embedder(MODEL)
    img = np.random.default_rng(0).integers(0, 255, (120, 90, 3), np.uint8)
    v = e.embed(img)
    assert v.ndim == 1 and abs(np.linalg.norm(v) - 1) < 1e-4 and np.allclose(v, e.embed(img))
