import numpy as np

from rpicam.geometry import containment, crop_with_pad, iou


def test_iou_identical_and_disjoint():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_iou_half_overlap():
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50 / 150) < 1e-9


def test_containment():
    assert containment((2, 2, 4, 4), (0, 0, 10, 10)) == 1.0
    assert containment((5, 0, 10, 10), (0, 0, 10, 10)) == 0.5


def test_crop_clamps_at_edges():
    f = np.zeros((100, 100, 3), np.uint8)
    c = crop_with_pad(f, (90, 90, 10, 10), 0.15)
    assert c.shape[:2] == (12, 12)  # pay = round(10*0.15) = 2 -> 88..100


def test_crop_adds_pad_inside_frame():
    f = np.zeros((100, 100, 3), np.uint8)
    assert crop_with_pad(f, (40, 40, 20, 20), 0.15).shape[:2] == (26, 26)


def test_crop_outside_returns_none():
    assert crop_with_pad(np.zeros((10, 10, 3), np.uint8), (50, 50, 5, 5), 0.15) is None


def test_render_overlay_is_transparent_rgba_with_boxes():
    from rpicam.camera import render_overlay
    from rpicam.pipeline import Shown
    img = render_overlay([Shown((10, 10, 50, 40), "termos", "memory")], (640, 480))
    assert img.shape == (480, 640, 4) and img.dtype == np.uint8
    assert img[300, 300, 3] == 0              # kutu dışı tamamen saydam
    assert img[30, 10, 3] == 255              # sol kenar çizgisi görünür
    assert tuple(img[30, 10, :3]) == (0, 128, 255)  # memory rengi RGB sırasında
