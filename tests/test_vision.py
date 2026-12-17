import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import soundfile as sf

from backend.app.domain.score import Note, Score
from backend.app.pipeline import vision, vision_alignment


def note(id, pitch=64, start=0.5, end=1.0, **kw):
    return Note(id=id, pitch=pitch, start=start, end=end, beat=start, length=end - start, **kw)


def test_positions_fret_geometry_and_capo():
    corners = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    wire1 = (1 - 2 ** (-1 / 12)) / 0.5
    assert vision._positions([(wire1 * 70, 0)], corners, 0, 12, 0) == {(1, 1)}
    assert vision._positions([(wire1 * 70, 0)], corners, 0, 12, 1) == set()
    assert not vision._positions([(wire1 * 70, 10)], corners, 0, 12, 0)


def test_calibration_rejects_invalid():
    with pytest.raises(ValueError):
        vision._calibration([[0, 0], [1, 1], [1, 0], [0, 1]], 0, 12)
    with pytest.raises(ValueError):
        vision._calibration([[0, 0], [1, 0], [1, 1], [0, 1]], 20, 12)


def test_missing_mediapipe_preserves_score(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    score = Score(duration=2, notes=[note("a")])
    assert vision.apply_visual(score, Path("unused"), [[0, 0], [1, 0], [1, 1], [0, 1]]) == 0
    assert score.notes[0].string is None
    assert score.warnings


def test_evidence_offset_locks_and_overlap(monkeypatch, tmp_path):
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 100))
    if not writer.isOpened():
        pytest.skip("video encoder unavailable")
    for _ in range(30):
        writer.write(np.zeros((100, 120, 3), np.uint8))
    writer.release()

    class Hands:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setitem(
        sys.modules,
        "mediapipe",
        SimpleNamespace(solutions=SimpleNamespace(hands=SimpleNamespace(Hands=Hands))),
    )
    tracked = []

    def track(previous, current, board):
        tracked.append(True)
        return board

    monkeypatch.setattr(vision, "_track", track)
    observed = []

    def tips(hands, frame):
        observed.append(True)
        return [(8, 0)]

    monkeypatch.setattr(vision, "_tips", tips)
    # E4 appears as 2nd string, fifth fret; feed that observation explicitly.
    monkeypatch.setattr(vision, "_positions", lambda *args: {(2, 5)})
    score = Score(
        duration=3,
        video_offset=0.2,
        notes=[
            note("a", start=0.2, end=0.8),
            note("b", start=0.3, end=0.6),
            note("locked", start=1, end=1.2, locked=True),
            note("manual", start=1.3, end=1.5, source="manual"),
            note("future", start=1.7, end=2, string=2, fret=5, locked=True),
            note("overlap_future", start=1.6, end=1.9),
        ],
    )
    assert vision.apply_visual(score, path, [[0, 0], [1, 0], [1, 1], [0, 1]]) == 1
    assert (score.notes[0].string, score.notes[0].fret, score.notes[0].source) == (2, 5, "vision")
    assert all(score.notes[i].string is None for i in (1, 2, 3, 5))
    assert observed
    assert len(tracked) >= 4  # first note at video time .2 + .2 + .04

    # 10 fps rounds the first two observation times to the same frame.
    # A short note cannot be confirmed by counting that frame twice.
    short = note("short", start=0.2, end=0.25)
    outside = note("outside", start=0.5, end=1.0, string=1, fret=0)
    score = Score(duration=3, notes=[short, outside])
    observed.clear()
    corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
    assert vision.apply_visual(score, path, corners, section=(0, 0.5)) == 0
    assert len(observed) == 1 and outside.source == "audio"
    failures = iter([True, False])
    monkeypatch.setattr(vision, "_track", lambda a, b, c: None if next(failures, False) else c)
    recovered = Score(duration=3, notes=[note("after", start=0.5, end=1.0)])
    assert vision.apply_visual(recovered, path, corners) == 1
    assert recovered.notes[0].visual_evidence == "tip"
    monkeypatch.setattr(vision, "_track", lambda *_: None)
    assert vision.apply_visual(score, path, corners) == 0
    assert "跟踪中断" in score.warnings[-1] and outside.string == 1


def test_consensus_prefers_unambiguous_tips_and_requires_timbre_for_range():
    n = note("a")
    s = Score(duration=2, notes=[n])
    exact = ({(2, 5)}, (4, 6))
    other = ({(3, 9)}, (8, 10))
    hand = (set(), (4, 6))
    assert vision._consensus(s, n, [exact]) is None
    assert vision._consensus(s, n, [exact, other]) is None
    assert vision._consensus(s, n, [exact, other, exact]) == (2, 5, "tip")
    assert vision._consensus(s, n, [hand, hand]) is None
    n.string_scores = [0.8, 0.2, 0, 0, 0, 0]
    assert vision._consensus(s, n, [hand, hand]) is None
    n.string_scores = [0.2, 0.8, 0, 0, 0, 0]
    assert vision._consensus(s, n, [hand, hand]) == (2, 5, "hand")
    assert vision._consensus(s, n, [hand, hand, other]) is None
    assert vision._consensus(s, n, [(set(), (4, 9))] * 3) is None
    assert vision._consensus(s, n, [({(1, 5)}, None)] * 3) is None


def test_fast_passage_needs_an_independent_tip_in_the_same_position():
    n = note("fast", pitch=65, string=1, fret=1, start=0.1, end=0.25)
    nearby = note("neighbor", string=3, fret=9, start=0.4, end=0.6)
    s = Score(duration=2, notes=[n, nearby])
    frames = [({(2, 6)}, (4, 7)), (set(), (4, 7))]
    assert vision._apply_observations(s, {0: frames}) == 0
    assert vision._apply_observations(s, {0: frames, 1: [({(3, 9)}, None)] * 2}) == 1
    assert n.source == "audio"
    assert vision._apply_observations(s, {0: frames, 1: [({(2, 5)}, None)] * 2}) == 2
    assert (n.string, n.fret, n.visual_evidence) == (2, 6, "context")


def test_relative_hand_range_with_capo():
    corners = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    tips = [(200 * (1 - 2 ** (-f / 12)), 30) for f in (1.5, 2.5, 8.5)]
    assert vision._hand_range(tips[:2], corners, 4, 12, 2) == (3, 6)
    assert vision._hand_range(tips[:1], corners, 4, 12, 2) is None
    assert vision._hand_range(tips, corners, 4, 12, 2) is None


def test_simultaneous_visual_swap_requires_support_for_both_notes():
    notes = [note("e", string=3, fret=9), note("f", pitch=65, string=2, fret=6)]
    score = Score(duration=2, notes=notes)
    frames = [({(2, 5), (3, 10)}, None)] * 2
    assert vision._apply_observations(score, {0: frames}) == 0
    notes[1].locked = True
    assert vision._apply_observations(score, {0: frames, 1: frames}) == 0
    notes[1].locked = False
    assert vision._apply_observations(score, {0: frames, 1: frames}) == 2
    assert [(n.string, n.fret, n.visual_evidence) for n in notes] == [(2, 5, "tip"), (3, 10, "tip")]
    assert Score.model_validate_json(score.model_dump_json()) == score


def test_track_rejects_textureless_board():
    frame = np.zeros((100, 100), np.uint8)
    corners = np.array([[5, 5], [95, 5], [95, 95], [5, 95]], np.float32)
    assert vision._track(frame, frame, corners) is None


def test_reservations_respect_half_open_and_future():
    notes = [
        note("a", start=0.5, end=1.0, string=2, fret=5),
        note("b", start=2.0, end=3.0, string=2, fret=5),
    ]
    reservations = vision._Reservations(notes)
    assert reservations.overlaps(2, 0.9, 1.1)
    assert not reservations.overlaps(2, 1.0, 2.0)
    assert reservations.overlaps(2, 1.9, 2.1)
    reservations.update(2, 0.5, 1.0, 0, False)
    assert not reservations.overlaps(2, 0.9, 1.1)


def test_alignment_drift_reduces_confidence(monkeypatch):
    rng = np.random.default_rng(1)
    main = rng.normal(size=7000)
    drifting = np.interp((np.arange(7000) - 50) / 1.004, np.arange(7000), main, left=0, right=0)
    monkeypatch.setattr(
        vision_alignment, "_onsets", lambda path: drifting if path == Path("video") else main
    )
    offset, confidence = vision.align(Path("video"), Path("main"))
    assert abs(offset - 0.5) < 0.08
    assert confidence < 0.3


def test_alignment_offset_and_silence(tmp_path):
    sr = 8000
    rng = np.random.default_rng(12)
    main = np.zeros(sr * 12, np.float32)
    for t in [1, 1.6, 2.9, 4.1, 5.8, 7.1, 8.5, 10.2]:
        pos = int(t * sr)
        main[pos : pos + 400] = rng.normal(size=400) * np.hanning(400)
    video = np.concatenate([np.zeros(sr), main])
    a, b = tmp_path / "video.wav", tmp_path / "main.wav"
    sf.write(a, video, sr)
    sf.write(b, main, sr)
    offset, confidence = vision.align(a, b)
    assert abs(offset - 1) < 0.06
    assert 0.3 <= confidence <= 1
    offset, confidence = vision.align(b, a)
    assert abs(offset + 1) < 0.06
    assert 0.3 <= confidence <= 1
    sf.write(a, np.zeros(sr * 12), sr)
    assert vision.align(a, b)[1] < 0.3
