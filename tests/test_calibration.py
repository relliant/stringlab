import cv2
import numpy as np
import pytest

from backend.app.pipeline.calibration import detect_board
from backend.app.pipeline.vision import _calibration


def board(*, nut=True, different_strings=True, missing_string=False):
    image = np.full((500, 1000, 3), 160, np.uint8)
    cv2.rectangle(image, (70, 185), (930, 275), (35, 35, 35), -1)
    for fret in range(13):
        if not nut and fret == 0:
            continue
        x = round(150 + 650 * (1 - 2 ** (-fret / 12)) / 0.5)
        cv2.line(image, (x, 195), (x, 265), (220, 220, 220), 6 if fret == 0 else 2)
    for string in range(6):
        if missing_string and string == 2:
            continue
        thickness = 2 if different_strings and string >= 3 else 1
        cv2.line(image, (130, 200 + 12 * string), (850, 200 + 12 * string), (210, 210, 210), thickness)
    return image


@pytest.mark.parametrize("angle", [0, 15, 30, -25, 90, 180])
def test_detects_rotated_board_and_preserves_string_order(angle):
    image = board()
    transform = cv2.getRotationMatrix2D((500, 250), angle, 1)
    # Use a large canvas so all corners remain in view for every rotation.
    transform[:, 2] += (200, 300)
    image = cv2.warpAffine(image, transform, (1400, 1100), borderValue=(160, 160, 160))
    result = detect_board(image)
    assert result is not None
    assert result["reference_fret"] == 0 and result["span"] == 12
    assert 0 < result["confidence"] <= 1
    corners = _calibration(result["corners"], 0, 12)
    actual = corners * [1399, 1099]
    expected = cv2.transform(
        np.array([[[150, 200], [800, 200], [800, 260], [150, 260]]], np.float32), transform
    )[0]
    assert np.max(np.linalg.norm(actual - expected, axis=1)) < 15


def test_horizontal_mirror_preserves_physical_corner_order():
    result = detect_board(cv2.flip(board(), 1))
    assert result is not None
    actual = np.asarray(result["corners"]) * [999, 499]
    expected = np.array([[849, 200], [199, 200], [199, 260], [849, 260]])
    assert np.max(np.linalg.norm(actual - expected, axis=1)) < 9


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.zeros((100, 100), np.uint8),
        np.zeros((100, 100, 3), np.float32),
        np.zeros((10, 10, 3), np.uint8),
        np.zeros((500, 1000, 3), np.uint8),
        board(nut=False),
        board(different_strings=False),
        board(missing_string=True),
    ],
)
def test_insufficient_evidence_is_rejected(image):
    assert detect_board(image) is None


def test_no_long_lines_still_checks_frets_and_rejects_subpixel_overflow(monkeypatch):
    from backend.app.pipeline import fret_grid

    corners = np.array([[150, 200], [999, 200], [999, 260], [150, 260]], np.float32)
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *args, **kwargs: None)
    monkeypatch.setattr(fret_grid, "long_board", lambda gray: (0.83, corners))
    result = detect_board(board())
    assert _calibration(result["corners"], 0, 12)[1, 0] == 1
    corners[1, 0] += 0.5
    assert detect_board(board()) is None


def test_long_fret_grid_recovers_hidden_nut_with_occlusion_and_perspective():
    from backend.app.pipeline.fret_grid import _fit

    v = 2 * (1 - 2 ** (-np.arange(25) / 12))
    wires = 135 + 500 * v * 1.09 / (1 + 0.09 * v)
    visible = np.delete(wires, [0, 4, 7, 15, 20])
    _, projected = _fit(np.repeat(visible, 2) + np.tile([-1, 1], len(visible)), 1280)
    assert np.max(abs(projected - wires)) < 2
    assert _fit(visible[:9], 1280) is None
