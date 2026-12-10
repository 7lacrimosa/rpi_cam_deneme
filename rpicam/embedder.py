"""Görsel parmak izi: ImageNet ile eğitilmiş MobileNetV2'nin havuzlanmış özellikleri (ONNX)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


class Embedder:
    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: preprocess(crop_bgr)})[0]
        v = np.asarray(out, np.float32).ravel()
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
