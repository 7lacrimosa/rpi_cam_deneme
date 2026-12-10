#!/usr/bin/env python3
"""Parmak izi modelini hazirlar: models/embedder.onnx

ONNX Model Zoo'daki MobileNetV2 modelini indirir ve siniflandiriciyi keser:
son GlobalAveragePool dugumunun ciktisi (1280 boyutlu) grafigin ciktisi olur.
Pi'de bir kez calistirin:  python3 tools/prepare_embedder.py
Gerekenler: pip install onnx onnxruntime
"""

import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models" / "mobilenetv2-12.onnx"
DST = ROOT / "models" / "embedder.onnx"


def main() -> None:
    import onnx
    from onnx.utils import extract_model

    SRC.parent.mkdir(parents=True, exist_ok=True)
    if not SRC.exists():
        print(f"Indiriliyor: {URL}")
        urllib.request.urlretrieve(URL, SRC)

    graph = onnx.load(str(SRC)).graph
    pools = [n for n in graph.node if n.op_type == "GlobalAveragePool"]
    if not pools:
        sys.exit("Modelde GlobalAveragePool dugumu bulunamadi; model beklenenden farkli.")
    feature = pools[-1].output[0]
    initializers = {i.name for i in graph.initializer}
    input_name = next(i.name for i in graph.input if i.name not in initializers)
    print(f"Giris: {input_name}  ->  ozellik ciktisi: {feature}")

    extract_model(str(SRC), str(DST), [input_name], [feature])

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(DST), providers=["CPUExecutionProvider"])
    out = sess.run(None, {input_name: np.zeros((1, 3, 224, 224), np.float32)})[0]
    print(f"Hazir: {DST}  (cikti boyutu {out.shape})")


if __name__ == "__main__":
    main()
