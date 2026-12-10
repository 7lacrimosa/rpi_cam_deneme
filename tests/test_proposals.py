import cv2
import numpy as np

from rpicam.config import ProposalConfig
from rpicam.geometry import iou
from rpicam.proposals import filter_known, find_candidates


def blank():
    return np.full((480, 640, 3), 40, np.uint8)


def test_two_objects_found():
    f = blank()
    cv2.rectangle(f, (50, 50), (150, 170), (220, 220, 220), -1)
    cv2.circle(f, (450, 300), 60, (0, 200, 255), -1)
    boxes = find_candidates(f, ProposalConfig())
    assert len(boxes) == 2
    assert any(iou(b, (50, 50, 101, 121)) > 0.6 for b in boxes)
    assert any(iou(b, (390, 240, 121, 121)) > 0.6 for b in boxes)


def test_uniform_frame_has_none():
    assert find_candidates(blank(), ProposalConfig()) == []


def test_tiny_and_huge_rejected():
    f = blank()
    cv2.rectangle(f, (10, 10), (13, 13), (255, 255, 255), -1)
    cv2.rectangle(f, (0, 0), (639, 479), (255, 255, 255), 8)
    assert find_candidates(f, ProposalConfig()) == []


def test_very_thin_line_rejected():
    f = blank()
    cv2.rectangle(f, (100, 200), (500, 206), (255, 255, 255), -1)
    assert find_candidates(f, ProposalConfig()) == []


def test_boxes_are_ints_in_frame_coords():
    f = blank()
    cv2.rectangle(f, (300, 100), (400, 220), (200, 200, 200), -1)
    (b,) = find_candidates(f, ProposalConfig())
    assert all(isinstance(v, int) for v in b)
    assert b[0] + b[2] <= 640 and b[1] + b[3] <= 480


def test_filter_known_drops_overlap_and_contained():
    out = filter_known([(0, 0, 100, 100), (300, 300, 50, 50), (10, 10, 20, 20)], [(0, 0, 100, 100)])
    assert out == [(300, 300, 50, 50)]
