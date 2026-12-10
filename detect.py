#!/usr/bin/env python3
"""Raspberry Pi AI Camera (IMX500) ile nesne tespiti.

Model kameranin icinde calisir; Pi yalnizca sonuclari okur ve kutulari cizer.
Resmi picamera2 IMX500 nesne tespiti ornegi temel alinarak yazilmistir.

Kullanim:
    python3 detect.py                # onizleme penceresiyle (masaustu gerekir)
    python3 detect.py --headless     # pencere yok, tespitler terminale yazilir (SSH icin)
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
from picamera2 import MappedArray, Picamera2
from picamera2.devices import IMX500
from picamera2.devices.imx500 import NetworkIntrinsics

DEFAULT_MODEL = "/usr/share/imx500-models/imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk"
DEFAULT_LABELS = Path(__file__).resolve().parent / "assets" / "coco_labels.txt"


class Detection:
    def __init__(self, coords, category, conf, metadata, imx500, picam2):
        self.category = int(category)
        self.conf = float(conf)
        # Modelin (0-1 arasi) koordinatlarini ana goruntu piksellerine cevir: (x, y, w, h)
        self.box = imx500.convert_inference_coords(coords, metadata, picam2)


def parse_args():
    p = argparse.ArgumentParser(description="IMX500 nesne tespiti")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model (.rpk) dosyasi")
    p.add_argument("--labels", default=str(DEFAULT_LABELS), help="Etiket dosyasi (satir basina bir sinif)")
    p.add_argument("--threshold", type=float, default=0.55, help="Minimum guven skoru")
    p.add_argument("--headless", action="store_true", help="Onizleme penceresi acma, sonuclari terminale yaz")
    return p.parse_args()


def main():
    args = parse_args()

    # IMX500 nesnesi Picamera2'den ONCE olusturulmali: modeli kameraya yukler.
    imx500 = IMX500(args.model)
    intrinsics = imx500.network_intrinsics or NetworkIntrinsics()
    if intrinsics.task is None:
        intrinsics.task = "object detection"
    if intrinsics.task != "object detection":
        sys.exit(f"Bu model bir nesne tespiti modeli degil (task={intrinsics.task}).")
    if intrinsics.labels is None:
        intrinsics.labels = Path(args.labels).read_text().splitlines()
    intrinsics.update_with_defaults()

    labels = intrinsics.labels
    if intrinsics.ignore_dash_labels:
        labels = [l for l in labels if l and l != "-"]

    picam2 = Picamera2(imx500.camera_num)
    config = picam2.create_preview_configuration(
        controls={"FrameRate": intrinsics.inference_rate}, buffer_count=12
    )

    last_detections = []

    def label_of(det):
        return labels[det.category] if det.category < len(labels) else str(det.category)

    def parse_detections(metadata):
        nonlocal last_detections
        outputs = imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            # Bu karede yeni cikarim sonucu yok; oncekileri kullan
            return last_detections

        _, input_h = imx500.get_input_size()
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        if intrinsics.bbox_normalization:
            boxes = boxes / input_h
        if intrinsics.bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]  # (x0,y0,x1,y1) -> (y0,x0,y1,x1)

        last_detections = [
            Detection(box, cls, score, metadata, imx500, picam2)
            for box, score, cls in zip(boxes, scores, classes)
            if score > args.threshold
        ]
        return last_detections

    def draw_detections(request, stream="main"):
        with MappedArray(request, stream) as m:
            for det in last_detections:
                x, y, w, h = det.box
                text = f"{label_of(det)} ({det.conf:.2f})"
                cv2.rectangle(m.array, (x, y), (x + w, y + h), (0, 255, 0, 0), 2)
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(y - 5, th + 5)
                cv2.rectangle(m.array, (x, ty - th - 4), (x + tw + 4, ty + base), (0, 0, 0, 0), cv2.FILLED)
                cv2.putText(m.array, text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255, 0), 1)

    print("Model kameraya yukleniyor (ilk calistirmada biraz surebilir)...")
    imx500.show_network_fw_progress_bar()
    picam2.start(config, show_preview=not args.headless)
    if intrinsics.preserve_aspect_ratio:
        imx500.set_auto_aspect_ratio()
    if not args.headless:
        picam2.pre_callback = draw_detections

    print("Calisiyor. Cikmak icin Ctrl+C.")
    last_print = 0.0
    try:
        while True:
            dets = parse_detections(picam2.capture_metadata())
            if args.headless and time.monotonic() - last_print >= 1.0:
                last_print = time.monotonic()
                summary = ", ".join(f"{label_of(d)} {d.conf:.2f}" for d in dets) or "-"
                print(f"[{time.strftime('%H:%M:%S')}] {len(dets)} nesne: {summary}")
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()


if __name__ == "__main__":
    main()
