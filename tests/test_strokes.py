from itertools import pairwise

import cv2
import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from backend import benchmark
from backend.app import worker
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import mutes, strokes, tab_mutes
from backend.app.pipeline.fretting import assign
from backend.app.services import phrase, qwen


def note(name, beat, string, fret=0, **kwargs):
    return Note(
        id=name,
        pitch=STANDARD[string - 1] + fret,
        beat=beat,
        length=0.25,
        start=beat * 0.5,
        end=beat * 0.5 + 0.11,
        string=string,
        fret=fret,
        **kwargs,
    )


def check(score):
    Score.model_validate_json(score.model_dump_json())
    for s in range(1, 7):
        assert all(
            a.beat + a.length <= b.beat for a, b in pairwise(n for n in score.notes if n.string == s)
        )


def test_visual_mutes_preserve_pitch_pair_and_end_notation_only():
    low = note("low", 1, 4)
    before = note("tail", 0.875, 3, 7)
    score = Score(duration=4, bpm=120, notes=[before, low])
    end = before.end
    assert (
        strokes.apply(score, {1: {4}, 1.25: {2, 3, 4}, 1.375: {2, 3, 4}}, {1: (3, 7, 5, 0, 0.85)}) == 7
    )
    assert before.length == 0.125 and before.end == end
    assert {(n.string, n.fret, n.technique) for n in score.notes if n.beat == 1} == {
        (5, 5, None),
        (3, 7, None),
        (4, 0, "dead"),
    }
    assert all(n.length == 0.125 for n in score.notes if n.beat >= 1.25)
    check(score)


def test_only_add_octave_with_real_pitch_or_supported_repetition():
    score = Score(duration=5, bpm=120, notes=[note("low", 1, 5, 5), note("high", 1.5, 3, 7)])
    strokes.apply(score, {}, {k: (3, 7, 5, 7, 0.87) for k in (1, 1.25, 1.5, 2.5)})
    assert len(score.notes) == 9
    assert {n.beat for n in score.notes} == {1, 1.25, 1.5}
    assert {n.pitch for n in score.notes} == {50, 57, 62}
    check(score)


def test_locked_tip_and_outside_are_immutable():
    original = [
        note("manual", 1, 1, source="manual"),
        note("locked", 1, 2, locked=True),
        note("tip", 1, 3, 4, source="vision", visual_evidence="tip"),
        note("outside", 0.875, 4),
    ]
    score = Score(duration=4, bpm=120, notes=original)
    before = [n.model_dump() for n in original]
    assert strokes.apply(score, {1: {1, 2, 3, 4, 5, 6}, 2: {2}}, {}, (0.5, 0.9)) == 2
    assert [n.model_dump() for n in original] == before
    check(score)


def test_reassign_and_ai_preserve_x_but_never_treat_it_as_pitch():
    x = note("x", 0, 1, technique="dead")
    n = note("pitched", 0, 2, 5)
    s = Score(duration=2, bpm=120, notes=[x, n])
    assign(s)
    assert x.string == 1 and not x.candidates and n.string != 1
    _, _, notes, boundary, neighbors = phrase._window(s, "pitched")
    assert notes == [n] and boundary == neighbors == []
    assert phrase._candidate(s, notes, boundary, "easy")[0].string != 1
    for module in (phrase, qwen):
        with pytest.raises(ValueError, match="闷音"):
            module.advise(s, qwen.Request(note_id="x"))
    result = benchmark.evaluate(Score(duration=2, notes=[n]), s)
    assert result["detected_notes"] == 1 and result["pitch_onset_f1_50ms"] == 1
    check(s)


def test_region_keeps_dead_string_and_recomputes_anchor_for_capo():
    first = note("a", 1, 2, technique="dead", locked=True)
    first.pitch += 2
    s = Score(duration=4, bpm=120, capo=2, notes=[first])
    cand = Score(
        duration=4,
        bpm=120,
        notes=[note("b", 1, 2, technique="dead"), note("c", 1, 3, technique="dead")],
    )
    worker.merge_region(s, cand, (0, 1))
    assert [(n.string, n.pitch) for n in s.notes] == [(2, 61), (3, 57)]
    assert first.locked
    check(s)


def example_frames(offset=0):
    for i in range(4):
        t = 2 * i + offset
        left = 200 * (i % 2)
        for j in range(40):
            # 96 px/s at 120 bpm, so a sixteenth spans 12 px.
            x = left + 10
            yield tab_mutes.View(
                t + j / 20,
                left,
                left + 200,
                left + 10 + 4.8 * j,
                tuple((x, s, 0.9) for s in [2, 3, 4]) if j < 8 else (),
            )


def test_measure_alignment_offset_static_and_bad_tempo():
    s = Score(duration=9, bpm=120, beats=[0.1], video_offset=1.5)
    frames = list(example_frames(1.5))
    hits, _ = tab_mutes.decode(frames, s)
    assert hits == {4 * k: {2, 3, 4} for k in range(4)}
    assert tab_mutes.decode(frames[:40], s) == ({}, {})
    assert tab_mutes.decode(frames, s.model_copy(update={"bpm": 91})) == ({}, {})
    still = [tab_mutes.View(f.time, f.left, f.right, f.left + 20, f.marks) for f in frames]
    assert tab_mutes.decode(still, s) == ({}, {})


def test_staff_and_three_crosses_with_noise_and_no_cursor():
    img = np.full((360, 600, 3), 249, dtype="uint8")
    img[160:340, 80:400] = [195, 246, 246]
    for i in range(6):
        y = 230 + i * 13
        cv2.line(img, (0, y), (599, y), (150, 150, 150))
        if i in [1, 2, 3]:
            img[y - 6 : y + 7, 199:212] = ((1 - tab_mutes._cross(6)[:, :, None]) * 245).astype("uint8")
        else:
            cv2.putText(
                img,
                str([0, 1, 2, 3, 7, 8][i]),
                (201, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (24, 24, 24),
                1,
                cv2.LINE_AA,
            )
    staff = tab_mutes._staff(img[:, :, 0])
    assert staff == (230, 13)
    assert tab_mutes._view(img, 0, staff) is None
    img[160:340, 190:192] = [180, 210, 210]
    view = tab_mutes._view(img, 0.1, staff)
    assert {s for _, s, _ in view.marks} == {2, 3, 4}
    assert tab_mutes._staff(np.full((400, 620), 255)) is None


def synth(kind):
    y = np.zeros(44100)
    t = np.arange(4410) / 22050
    wave = sum(
        a * np.sin(2 * np.pi * t * 110 * j)
        for j, a in [(1, 0.2), (2, 0.14), (5, 0.08), (11, 0.05), (12, 0.04), (14, 0.04)]
    )
    noise = np.random.default_rng(8).normal(size=len(t))
    if kind == "x":
        wave = sosfilt(butter(3, (1100, 5200), fs=22050, btype="bandpass", output="sos"), noise)
    if kind == "noise":
        wave = noise
    wave *= np.exp(-t / ({"x": 0.023, "noise": 0.023, "palm": 0.04, "ring": 0.38}[kind]))
    for i in [1, 2, 3, 4]:
        y[i * 5512 : i * 5512 + 4410] = wave
    return y


@pytest.mark.parametrize("kind", ["x", "noise", "palm", "ring"])
def test_audio_mutes_and_pitched_controls(kind, tmp_path):
    path = tmp_path / "track.wav"
    sf.write(path, synth(kind), 22050, subtype="FLOAT")
    beats = [0.5, 1, 1.5, 2] if kind in ("palm", "ring") else [0, 2.5]
    s = Score(duration=2, bpm=120, notes=[note(str(i), b, 5) for i, b in enumerate(beats)])
    mutes.apply(s, path)
    if kind == "x":
        assert sum(n.technique == "dead" for n in s.notes) == 4
    elif kind == "palm":
        assert sum(n.technique == "palm_mute" and n.pitch == 45 for n in s.notes) >= 3
    else:
        assert not any(n.technique for n in s.notes)
    check(s)


def test_mixed_and_weak_scratches_require_independent_hits_and_keep_ringing_strings(
    tmp_path, monkeypatch
):
    path = tmp_path / "test.wav"
    sf.write(path, np.zeros(44100), 22050)
    calls = [(0.25, None, "weak"), (0.5, None, "clear")]
    monkeypatch.setattr(mutes, "_transients", lambda _: iter(calls))
    current = note("hold", 0, 3, 7)
    current.length, current.end = 2.5, 1.25
    chord = note("chord", 1, 4, 2)
    manual = note("manual", 1.5, 5, 5, locked=True)
    s = Score(duration=2, bpm=120, notes=[current, chord, manual, note("last", 3.5, 3)])
    original = s.model_dump()
    mutes.apply(s, path)
    assert s.model_dump() == original
    calls.extend([(t, None, "clear") for t in (0.75, 0.875, 1, 1.125, 1.25)])
    mutes.apply(s, path, detect_x=False)
    assert s.model_dump() == original
    mutes.apply(s, path)
    xs = [n for n in s.notes if n.technique == "dead"]
    assert sorted(n.beat for n in xs) == [0.5, 1, 1.75, 2, 2.25, 2.5]
    assert all(n.string != 3 for n in xs if n.beat < 2.5)
    assert [n.model_dump() for n in s.notes if n.technique != "dead"] == original["notes"]
    check(s)


def test_palm_runs_split_at_pauses_without_discarding_a_complete_run():
    notes = [note(str(i), beat, 5) for i, beat in enumerate([0, 0.5, 1, 3, 3.5])]
    assert mutes._palm_runs({5: list(enumerate(notes))}) == 3
    assert [n.technique for n in notes] == ["palm_mute"] * 3 + [None, None]


def test_failed_tab_pass_does_not_mutate_pitch_or_hide_cancellation(tmp_path, monkeypatch):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(22050), 22050)
    s = Score(duration=1, notes=[note("a", 0, 2)])

    def fail(*args):
        raise RuntimeError("test")

    monkeypatch.setattr(tab_mutes, "views", fail)
    result = worker.stroke_assist(s, path, "bad", None, lambda *args: None)
    assert result.notes == s.notes and "附谱" in result.warnings[0]

    def cancel(*args):
        raise worker.Cancelled()

    with pytest.raises(worker.Cancelled):
        worker.stroke_assist(s, path, None, None, cancel)
