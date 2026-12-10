"""IMX500 + Picamera2: kare ve COCO tespitleri. Yalnızca Pi'de çalışır."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CameraConfig
from .geometry import Detection

COLORS = {"coco": (0, 200, 0), "memory": (255, 128, 0), "pending": (0, 165, 255)}  # BGR


def render_overlay(shown: list, size: tuple[int, int]) -> np.ndarray:
    """Kutuları saydam bir RGBA katmana çizer.

    Kutular analiz edilen kareye ÇİZİLMEZ: aksi halde aday bulucu kendi çizdiği
    kutuları nesne sanar. Bu katman yalnızca önizlemede kare üstüne bindirilir.
    """
    w, h = size
    img = np.zeros((h, w, 4), np.uint8)
    for s in shown:
        x, y, bw, bh = s.box
        b, g, r = COLORS.get(s.kind, (255, 255, 255))
        color = (r, g, b, 255)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
        (tw, th), base = cv2.getTextSize(s.text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y - 5, th + 5)
        cv2.rectangle(img, (x, ty - th - 4), (x + tw + 4, ty + base), color, cv2.FILLED)
        cv2.putText(img, s.text, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0, 255), 1)
    return img


class ImxCamera:
    def __init__(self, cfg: CameraConfig):
        from picamera2 import Picamera2
        from picamera2.devices import IMX500
        from picamera2.devices.imx500 import NetworkIntrinsics

        self.cfg = cfg
        # IMX500 nesnesi Picamera2'den ONCE olusturulmali: modeli kameraya yukler.
        self.imx500 = IMX500(cfg.model)
        intr = self.imx500.network_intrinsics or NetworkIntrinsics()
        if intr.task is None:
            intr.task = "object detection"
        if intr.task != "object detection":
            raise RuntimeError(f"Bu model bir nesne tespiti modeli degil (task={intr.task}).")
        if intr.labels is None:
            intr.labels = Path(cfg.labels_path).read_text(encoding="utf-8").splitlines()
        intr.update_with_defaults()
        self.intr = intr
        self.labels = [l for l in intr.labels if l and l != "-"] if intr.ignore_dash_labels else intr.labels

        self.picam2 = Picamera2(self.imx500.camera_num)
        self.config = self.picam2.create_preview_configuration(
            main={"format": "RGB888", "size": tuple(cfg.main_size)},
            controls={"FrameRate": intr.inference_rate},
            buffer_count=12,
        )
        self._last: list[Detection] = []
        self._preview = False

    def start(self, show_preview: bool) -> None:
        self.imx500.show_network_fw_progress_bar()
        self.picam2.start(self.config, show_preview=show_preview)
        if self.intr.preserve_aspect_ratio:
            self.imx500.set_auto_aspect_ratio()
        self._preview = show_preview

    def _label(self, cls: int) -> str:
        return self.labels[cls] if 0 <= cls < len(self.labels) else str(cls)

    def _parse(self, metadata: dict) -> list[Detection]:
        outputs = self.imx500.get_outputs(metadata, add_batch=True)
        if outputs is None:
            return self._last  # bu karede yeni cikarim yok
        _, input_h = self.imx500.get_input_size()
        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
        if self.intr.bbox_normalization:
            boxes = boxes / input_h
        if self.intr.bbox_order == "xy":
            boxes = boxes[:, [1, 0, 3, 2]]
        dets = []
        for box, score, cls in zip(boxes, scores, classes):
            if score <= self.cfg.threshold:
                continue
            x, y, w, h = (int(v) for v in self.imx500.convert_inference_coords(box, metadata, self.picam2))
            if w > 0 and h > 0:
                dets.append(Detection((x, y, w, h), "coco", self._label(int(cls)), float(score)))
        self._last = dets
        return dets

    def capture(self) -> tuple[np.ndarray, list[Detection]]:
        request = self.picam2.capture_request()
        try:
            frame = request.make_array("main").copy()  # RGB888 -> numpy BGR sirasinda
            metadata = request.get_metadata()
        finally:
            request.release()
        return frame, self._parse(metadata)

    def set_overlay(self, shown: list) -> None:
        if self._preview:
            self.picam2.set_overlay(render_overlay(shown, tuple(self.cfg.main_size)))

    def stop(self) -> None:
        self.picam2.stop()
