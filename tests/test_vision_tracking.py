import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.app.domain.score import Note, Score
from backend.app.pipeline import vision
from backend.app.pipeline.finger_tracks import FingerTracks, HandFrame, finger_evidence
from backend.app.pipeline.neck_recovery import BoardReference, BoardTracker

BOARD = np.float32([[65, 100], [510, 100], [510, 174], [65, 174]])


def texture(seed=17):
    rng = np.random.default_rng(seed)
    gray = np.full((300, 640), 28, np.uint8)
    grain = rng.integers(0, 240, (75, 446), dtype=np.uint8)
    gray[100:175, 65:511] = cv2.GaussianBlur(grain, (3, 3), 0.65)
    for i in range(6):
        cv2.line(gray, (65, 100 + i * 14), (510, 100 + i * 14), 200, 1)
    for f in range(13):
        x = round(65 + 890 * (1 - 2 ** (-f / 12)))
        cv2.line(gray, (x, 100), (x, 174), 220, 2)
    return gray


def move(gray, board=BOARD):
    transform = cv2.getRotationMatrix2D((320, 150), 7, 0.93)
    transform[:, 2] += (78, 29)
    image = cv2.warpAffine(gray, transform, (640, 300))
    return image, cv2.transform(board[None], transform)[0]


def pixels(board, tips, origin=0, span=12):
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), board)
    pts = np.float32(
        [[(1 - 2 ** (-(f - origin) / 12)) / (1 - 2 ** (-span / 12)), (s - 1) / 5] for f, s in tips]
    )
    return cv2.perspectiveTransform(pts[None], transform)[0].tolist()


@pytest.mark.parametrize("reverse", [False, True])
def test_relocate_preserves_manual_span_capo_and_string_order(reverse):
    gray = texture()
    board = BOARD[::-1].copy() if reverse else BOARD
    reference = BoardReference(gray, board)
    image, expected = move(gray, board)
    found = reference.locate(image)
    assert found is not None
    np.testing.assert_allclose(found, expected, atol=2)
    # Physical reference fret 6, capo 2, manual eight-fret span.
    tips = pixels(expected, [(5.6, 2), (6.5, 4), (7.6, 3), (8.6, 5)], 4, 8)
    assert vision._positions(tips[:1], found, 6, 8, 2) == {(2, 6)}
    _, points = FingerTracks(6, 8, 2).select(tips, found, 0)
    np.testing.assert_allclose(points[0], [5.6, 2], atol=0.1)
    edge = pixels(expected, [(4.5, 2), (5.5, 3)], 4, 8)
    assert vision._hand_range(edge, found, 6, 8, 2) == (5, 7)
    edge = pixels(expected, [(10.5, 2), (11.5, 3)], 4, 8)
    assert vision._hand_range(edge, found, 6, 8, 2) == (10, 12)


def test_relocation_rejects_blank_reflection_unrelated_and_local_patch():
    gray = texture()
    blank = np.zeros_like(gray)
    assert BoardReference(blank, BOARD).locate(gray) is None
    reference = BoardReference(gray, BOARD)
    assert reference.locate(blank) is None
    assert reference.locate(cv2.flip(gray, 1)) is None
    other = texture(88)
    assert vision._track(gray, other, BOARD) is None
    assert reference.locate(other) is None
    other[:, 270:345] = gray[:, 270:345]
    assert reference.locate(other) is None
    # The same central texture cannot establish that the reference end (e.g.
    # the nut or a capo) survived a cut unchanged.
    changed = gray.copy()
    changed[:, 65:125] = 0
    assert reference.locate(changed) is None


def test_long_occlusion_requires_followup_frame_and_stops_searching():
    gray = texture()
    blank = np.zeros_like(gray)
    shifted, expected = move(gray)
    tracker = BoardTracker(gray, BOARD, 30, vision._track)
    for number in (3, 4, 5, 6, 12):
        tracker.update(blank, number)
    assert tracker.trusted == 0 and tracker.next_frame(12) == 18
    tracker.update(shifted, 18)
    assert tracker.trusted == 0 and tracker.next_frame(18) == 19
    tracker.update(blank, 19)
    assert tracker.trusted == 0
    tracker.update(shifted, 24)
    tracker.update(shifted, 25)
    assert tracker.trusted == 25 and tracker.epoch == 1
    np.testing.assert_allclose(tracker.board, expected, atol=2)
    for number in range(31, 104, 6):
        tracker.update(blank, number)
    assert tracker.expired and tracker.trusted == 25


def test_choose_fretting_hand_by_anatomy_and_motion_not_detection_order():
    fingers = FingerTracks(0, 12, 0)
    a = pixels(BOARD, [(4.5, 2), (5.4, 3), (6.6, 2), (7.5, 3)])
    b = pixels(BOARD, [(8.5, 4), (9.4, 5), (10.6, 6), (11.5, 4)])
    picking = pixels(BOARD, [(15, 4)] * 4)
    assert fingers.select(picking, BOARD, 0) is None
    assert fingers.select(a + b, BOARD, 0.03) is None
    assert fingers.select(a + picking, BOARD, 0.06)[0] == a
    identity = fingers.track
    assert fingers.select(picking + a, BOARD, 0.1)[0] == a
    assert fingers.select(b + a, BOARD, 0.13)[0] == a
    assert fingers.track == identity
    assert fingers.select(a + a, BOARD, 0.16) is None
    assert fingers.select(a, BOARD, 0.2)[0] == a and fingers.track != identity
    identity = fingers.track
    assert fingers.select(b, BOARD, 0.24)[0] == b and fingers.track != identity
    identity = fingers.track
    assert fingers.select(b, BOARD, 0.5)[0] == b and fingers.track != identity


def sample(time, finger=0, track=1, fret=4.6, string=2):
    pts = np.float32([(7.3, 4)] * 4)
    hits = [None] * 4
    if finger is not None:
        pts[finger] = fret, string
        if fret < 5 and string == 2:
            hits[finger] = (2, 5)
    return HandFrame(time, track, pts, tuple(hits), (4, 8))


@pytest.mark.parametrize(
    "samples",
    [
        [sample(0), sample(0)],
        [sample(0), sample(0.04, finger=1)],
        [sample(0), sample(0.04, track=2)],
        [sample(0), sample(0.04, finger=None), sample(0.08)],
        [sample(0), sample(0.04), sample(0.14, finger=None)],
        [sample(0.14), sample(0.22)],
        [sample(0), sample(0.22)],
    ],
)
def test_different_fingers_tracks_releases_and_late_contacts_are_not_direct_votes(samples):
    frames, _ = finger_evidence(samples, {(2, 5)}, 0.08)
    assert sum((2, 5) in hits for hits, _ in frames) < 2


def test_sustain_can_confirm_an_attack_but_wire_proximity_only_breaks_phrase_ties():
    frames, held = finger_evidence([sample(0.08), sample(0.14), sample(0.22)], {(2, 5)}, 0.08)
    assert sum((2, 5) in hits for hits, _ in frames) == 2
    assert held == {(2, 5)}
    frames, held = finger_evidence([sample(0, fret=5.2), sample(0.04, fret=5.3)], {(2, 5)}, 0.08)
    assert held == {(2, 5)} and not any(hits for hits, _ in frames)
    note = Note(id="test", pitch=64, string=1, fret=0, start=0, end=0.3, beat=0, length=0.5)
    score = Score(duration=1, notes=[note])
    assert vision._apply_observations(score, {0: frames}, {0: held}) == 0
    assert note.fret == 0


def test_weak_proximity_can_only_resolve_a_tie_inside_a_verified_phrase():
    notes = [
        Note(id=str(i), pitch=p, start=i * 0.2, end=i * 0.2 + 0.1, beat=i, length=0.5)
        for i, p in enumerate([66, 64, 63, 52])
    ]
    score = Score(duration=2, notes=notes)
    frames = {i: [(set(), (7, 12))] * 2 for i in range(4)}
    held = {3: {(5, 7)}}
    assert vision._apply_observations(score, frames, held) == 0
    frames[0] = [({(3, 11)}, (7, 12))] * 2
    frames[1] = [({(3, 9)}, (7, 12))] * 2
    control = score.model_copy(deep=True)
    vision._apply_observations(control, frames)
    assert control.notes[3].string is None
    vision._apply_observations(score, frames, held)
    assert (notes[3].string, notes[3].fret, notes[3].visual_evidence) == (5, 7, "phrase")


def test_recovery_does_not_join_context_anchors_across_the_gap():
    notes = [
        Note(id=str(i), pitch=64, string=3, fret=9, start=t, end=t + 0.1, beat=i, length=0.5)
        for i, t in enumerate([0, 0.4])
    ]
    score = Score(duration=1, notes=notes)
    tracks = {0: {0: [sample(0), sample(0.04)]}, 1: {1: [sample(0.4), sample(0.44, finger=None)]}}
    assert vision._apply_tracks(score, tracks, 25) == 1
    assert notes[0].visual_evidence == "tip" and notes[1].source == "audio"


def test_apply_after_occlusion_honours_offset_selection_and_protected_notes(monkeypatch):
    gray = texture()
    shifted, board = move(gray)
    blank = np.zeros_like(gray)
    frames = [gray] * 3 + [blank] * 11 + [shifted] * 35

    class Capture:
        index = 0

        def isOpened(self):
            return True

        def get(self, key):
            return 30

        def read(self):
            self.index += 1
            return True, cv2.cvtColor(frames[self.index - 1], cv2.COLOR_GRAY2BGR)

        def grab(self):
            self.index += 1
            return True

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: Capture())
    mp = SimpleNamespace(
        solutions=SimpleNamespace(hands=SimpleNamespace(Hands=lambda **kw: nullcontext()))
    )
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    tips = pixels(board, [(4.6, 2), (5.6, 4), (6.4, 3), (7.6, 5)])
    calls = []

    def observe(hands, frame):
        assert frame.any()
        calls.append(True)
        return tips

    monkeypatch.setattr(vision, "_tips", observe)
    notes = [
        Note(id=f"n{i}", pitch=64, string=1, fret=0, start=t, end=t + 0.13, beat=i, length=0.5)
        for i, t in enumerate([0, 0.25, 0.5, 0.7, 0.9, 1.1])
    ]
    notes[3].locked = True
    notes[4].source = "manual"
    s = Score(duration=2, notes=notes, video_offset=0.2)
    before = s.model_copy(deep=True)
    corners = (BOARD / [639, 299]).tolist()
    assert vision.apply_visual(s, Path("video"), corners, section=(0, 1)) == 1
    assert any("自动重新定位" in w for w in s.warnings)
    assert len(calls) == 3
    assert (notes[2].string, notes[2].fret, notes[2].visual_evidence) == (2, 5, "tip")
    for i, n in enumerate(notes):
        if i != 2:
            assert n == before.notes[i]
        else:
            ignored = {"string", "fret", "source", "visual_evidence"}
            assert n.model_dump(exclude=ignored) == before.notes[i].model_dump(exclude=ignored)
    assert Score.model_validate_json(s.model_dump_json()) == s
