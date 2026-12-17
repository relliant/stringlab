from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from backend.app import store, worker
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import calibration, neck_position, video_phrase, vision
from backend.app.pipeline.neck_position import Hand
from backend.app.pipeline.video_phrase import Sample, refine, track_positions


def board(wood, angle, *, dots=True, covered=True):
    frame = np.full((480, 852, 3), 100, np.uint8)
    wires = 75 + np.rint(850 * (1 - 2 ** (-np.arange(23) / 12))).astype(int)
    # First visible wire is fret 2. There is no nut in this view.
    frame[212:269, wires[2] - 4 : wires[22] + 4] = wood
    ink = (255 - wood,) * 3
    for i in range(2, 23):
        cv2.line(frame, (wires[i], 215), (wires[i], 265), ink, 2)
        if dots and i in [3, 5, 7, 9, 12, 15, 17, 19, 21]:
            for y in [228, 252] if i == 12 else [240]:
                cv2.circle(frame, ((wires[i - 1] + wires[i]) // 2, y), 5, ink, -1)
    if covered:
        frame[184:280, wires[6] : wires[10]] = (65, 91, 218)
    return cv2.warpAffine(frame, cv2.getRotationMatrix2D((426, 240), angle, 1), (852, 480))


@pytest.mark.parametrize("angle", [-20, 0, 30, 170])
@pytest.mark.parametrize("wood", [50, 180])
def test_recovers_physical_frets_from_inlays_without_nut(wood, angle):
    (view,) = neck_position.hand_candidates(board(wood, angle))
    assert abs(view.center - 8.5) < 0.6


def test_no_silhouette_without_markers_or_missing_wires():
    assert not neck_position.hand_candidates(board(50, 0, dots=False))
    assert not neck_position.hand_candidates(board(180, 30, covered=False))
    assert not neck_position.hand_candidates(np.zeros((256, 520, 3), np.uint8))


def test_tab_overlay_and_short_spans_cannot_calibrate(monkeypatch):
    frame = np.full((400, 750, 3), 245, np.uint8)
    for i in range(6):
        cv2.line(frame, (50, 150 + 12 * i), (700, 150 + 12 * i), (0, 0, 0), 1)
    for i in range(19):
        cv2.line(frame, (60 + i * 33, 150), (60 + i * 33, 210), (0, 0, 0), 2)
    assert not neck_position.hand_candidates(frame)
    corners = np.array([[50, 150], [700, 150], [700, 210], [50, 210]], np.float32)
    monkeypatch.setattr(calibration, "_candidate", lambda *_: [(0.96, corners)])
    assert calibration.detect_board(frame) is None
    frame[151:210] = 80
    corners[[1, 2], 0] = 280
    assert calibration.detect_board(frame) is None


def hand(center, x=200):
    return Hand(center, np.array([x, 50]), np.array([1, 0]), 40)


def test_octave_ambiguity_requires_independent_anchors_and_no_cut():
    image = np.zeros((100, 220, 3), np.uint8)
    views = [(hand(8),), (hand(8), hand(10, 250)), (hand(8),)]
    assert [p.center for p in track_positions((i / 6, image, v) for i, v in enumerate(views))] == [
        8
    ] * 3
    assert not track_positions((i / 6, image, views[1]) for i in range(5))
    assert not track_positions((i / 6, image + 200 * (i == 2), v) for i, v in enumerate(views))


def test_rejects_spike_reacquires_shift_and_stops_at_cut_or_gap():
    image = np.zeros((64, 64, 3), np.uint8)
    centers = [8, 8, 21, 8, 8, 14, 14, 14, None, None, None, None, 7, 7, 7, None]
    path = track_positions(
        (i / 6, image + 200 * (i == 15), (hand(c),) if c else ()) for i, c in enumerate(centers)
    )
    assert [p.center for p in path] == [8] * 4 + [14] * 3 + [7] * 3
    assert path[-1].shot != path[0].shot
    for t in (1.6, 2.55):
        assert video_phrase._at(t, path, [p.time for p in path]) is None


def phrase(pitches=(62, 62, 62, 62, 62, 62), capo=0, tuning=STANDARD):
    notes = [
        Note(
            id=str(i),
            start=i * 0.2,
            end=i * 0.2 + 0.15,
            beat=i / 2,
            length=0.5,
            pitch=p + capo,
            string=2,
            fret=p - tuning[1],
        )
        for i, p in enumerate(pitches)
    ]
    return Score(duration=3, notes=notes, tuning=tuning, capo=capo)


def path(center=8, offset=0):
    return [Sample(i * 0.2 + offset, center, 0) for i in range(9)]


def test_automatic_phrase_uses_physical_capo_and_actual_tuning():
    score = phrase(capo=2, tuning=[64, 59, 54, 50, 45, 38])
    score.video_offset = 2.0
    assert not refine(score, path(10))
    assert refine(score, path(10, 2)) == 6
    assert all((n.string, n.fret, n.visual_evidence) == (3, 8, "range") for n in score.notes)
    Score.model_validate_json(score.model_dump_json())


def test_protects_frozen_positions_outside_region_and_times():
    score = phrase((62,) * 10)
    score.notes[1].locked = True
    score.notes[2].source = "manual"
    score.notes[3].source = "vision"
    score.notes[3].visual_evidence = "tip"
    before = score.model_copy(deep=True)
    assert refine(score, path(), (0.1, 1.55)) == 4
    assert score.notes[:4] == before.notes[:4] and score.notes[8:] == before.notes[8:]
    for a, b in zip(before.notes, score.notes):
        assert a.model_dump(exclude={"source", "visual_evidence", "string", "fret"}) == b.model_dump(
            exclude={"source", "visual_evidence", "string", "fret"}
        )


def test_ties_need_a_phrase_and_corroborated_melodic_neighbours():
    score = phrase((66, 67, 66, 64, 66))
    assert not refine(score, path(10)[:2])
    assert refine(score, path(10)) == 5
    assert [n.fret for n in score.notes] == [11, 12, 11, 9, 11]
    assert not refine(phrase((67,) * 6), path(10))


def test_preserves_playable_passing_note_between_calibrated_anchors():
    score = phrase((62, 62, 62, 65, 62, 66, 62, 62, 62))
    for i in (3, 5):
        score.notes[i].source = "vision"
        score.notes[i].visual_evidence = "phrase"
    assert refine(score, path()) > 0
    assert score.notes[4].string == 2 and score.notes[4].source == "audio"


def test_future_reservations_and_open_strings_are_respected():
    score = phrase()
    score.notes[0].length = 0.75
    score.notes[1].beat = 0.75
    score.notes[1].length = 0.25
    score.notes.append(
        Note(
            id="fixed",
            start=0.1,
            end=0.3,
            beat=0.25,
            length=0.5,
            pitch=64,
            string=3,
            fret=9,
            locked=True,
        )
    )
    assert refine(score, path()) > 0
    assert score.notes[0].string == 2 and all(n.string for n in score.notes)
    score = phrase((59,) * 6)
    for n in score.notes:
        n.string_scores = [0, 1, 0, 0, 0, 0]
    assert not refine(score, path(9))


def test_video_failure_is_atomic_and_cancellation_is_not_swallowed(monkeypatch, tmp_path):
    score = phrase()

    def bad(trial, *args, **kwargs):
        trial.notes[0].string = 1
        raise cv2.error("decode failed")

    monkeypatch.setattr(video_phrase, "apply_automatic", bad)
    assert worker.video_assist(score, tmp_path, store.Options(), Mock()).notes == phrase().notes
    assert "视频辅助未完成" in score.warnings[-1]
    with pytest.raises(worker.Cancelled):
        worker.video_assist(score, tmp_path, store.Options(), Mock(side_effect=worker.Cancelled))


def test_manual_calibration_takes_priority(monkeypatch, tmp_path):
    auto = Mock()
    manual = Mock(return_value=0)
    monkeypatch.setattr(video_phrase, "apply_automatic", auto)
    monkeypatch.setattr(vision, "apply_visual", manual)
    opts = store.Options(corners=[[0, 0], [1, 0], [1, 1], [0, 1]], section=(0.2, 0.8))
    worker.video_assist(phrase(), tmp_path, opts, Mock())
    assert manual.call_args.kwargs["section"] == opts.section
    auto.assert_not_called()
