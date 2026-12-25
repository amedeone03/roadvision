"""Skipping the overlay must not change what the lane detector finds."""

import cv2
import numpy as np

from src.lanes.lane_detector import detect_lane


def _road(lines=True):
    frame = np.full((1080, 1920, 3), 60, np.uint8)
    if lines:
        cv2.line(frame, (480, 1000), (840, 700), (255, 255, 255), 8)
        cv2.line(frame, (1440, 1000), (1080, 700), (255, 255, 255), 8)
    return frame


def test_skipping_the_overlay_keeps_the_detection():
    frame = _road()
    before = frame.copy()

    drawn, expected = detect_lane(frame)
    skipped, found = detect_lane(frame, draw=False)

    assert expected["valid"] is True
    assert found == expected
    assert skipped is None
    assert drawn.shape == frame.shape and not np.array_equal(drawn, frame)
    assert np.array_equal(frame, before)


def test_skipping_the_overlay_keeps_a_rejected_frame():
    frame = _road(lines=False)

    drawn, expected = detect_lane(frame)
    skipped, found = detect_lane(frame, draw=False)

    assert expected["valid"] is False
    assert found == expected
    assert skipped is None
    assert drawn is not frame and np.array_equal(drawn, frame)
