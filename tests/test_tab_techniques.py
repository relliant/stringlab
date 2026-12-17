import hashlib
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from backend.app.domain.legato import endpoints, links, reserved, slides, validate_edit
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import mute_model, mutes, tab_apply, tab_mutes, tab_symbols
from backend.app.pipeline.tab_symbols import Symbol
from backend.app.worker import stroke_assist


def note(i, fret, string=3, **kwargs):
    return Note(
        id=f"n{i}".replace(".", "_"),
        pitch=STANDARD[string - 1] + fret,
        string=string,
        fret=fret,
        beat=i * 0.25,
        length=0.25,
        start=0.25 + i * 0.125,
        end=0.375 + i * 0.125,
        **kwargs,
    )


@pytest.fixture
def track(tmp_path):
    path = tmp_path / "guitar.wav"
    sf.write(path, np.zeros(22050), 22050)
    return path


def chain():
    a, b, c = note(0, 7), note(1, 5, 2), note(2, 7)
    a.length = 0.5
    return Score(bpm=120, beats=[0.25, 0.75], duration=1, notes=[a, b, c])


HP = [Symbol("pull", 3, 9, 7, 0.25, 0.5, 0.95), Symbol("hammer", 3, 7, 9, 0, 0.25, 0.81)]


def test_worker_commits_weaker_first_step_before_return(monkeypatch, track):
    s = chain()
    monkeypatch.setattr(tab_mutes, "views", lambda *a: [tab_mutes.View(0, 0, 20, 10, ())])
    monkeypatch.setattr(tab_mutes, "techniques", lambda *a: HP)
    updated = stroke_assist(s, track, "clip", None, lambda *a: None, covered=set())
    assert [n.fret for n in updated.notes] == [7, 9, 7]
    assert set(links(updated.notes)) == {"n1", "n2"}
    assert all(n.technique_source == "tab" for n in updated.notes[1:])
    assert [(n.start, n.end) for n in updated.notes] == [(n.start, n.end) for n in s.notes]
    assert tab_apply.apply(updated, HP, track) == 0
    assert not links(s.notes)


@pytest.mark.parametrize("reason", ["manual", "tip", "locked", "selection", "x", "rest", "reversed"])
def test_conflicting_connection_preserves_original(track, reason):
    s = chain()
    a, b, _ = s.notes
    section = None
    symbol = HP[1]
    if reason == "manual":
        b.source = "manual"
    if reason == "tip":
        b.source = "vision"
        b.visual_evidence = "tip"
    if reason == "locked":
        b.locked = True
    if reason == "selection":
        section = (b.start, 1)
    if reason == "x":
        a.length = 0.125
        s.notes.insert(1, note(0.5, 0, technique="dead"))
        s.notes[1].length = 0.125
    if reason == "rest":
        a.length = 0.125
    if reason == "reversed":
        symbol = replace(symbol, kind="pull")
    before = s.model_dump()
    assert not tab_apply.apply(s, [symbol], track, section)
    assert before == s.model_dump()


def test_missing_source_requires_several_harmonics(track):
    s = chain()
    s.notes = s.notes[2:]
    assert not tab_apply.apply(s, HP, track)
    t = np.arange(22050) / 22050
    phase = t * 2 * np.pi * 440 * 2 ** ((64 - 69) / 12)
    sf.write(track, 0.2 * np.sin(phase * 2), 22050)
    assert not tab_apply.apply(s, HP, track)
    sf.write(track, sum(0.1 * np.sin(phase * k) for k in [1, 3, 4, 5]), 22050)
    assert not tab_apply.apply(s, [replace(HP[0], strength=0.74)], track)
    assert tab_apply.apply(s, HP, track) == 1
    a, b = s.notes
    assert a.source == "vision" and a.pitch == 64 and b.legato_from == a.id
    Score.model_validate_json(s.model_dump_json())


def test_slide_target_and_edit_provenance(track):
    s = chain()
    sym = [replace(h, kind="slide") for h in HP]
    assert tab_apply.apply(s, sym, track) == 2
    assert set(slides(s.notes)) == {"n0", "n1"}
    assert endpoints(s.notes) == reserved(s.notes, 0.3, 1) == {"n0", "n1", "n2"}
    with pytest.raises(ValidationError, match="滑音"):
        Score(notes=s.notes[:-1], duration=1)
    previous = s.model_copy(deep=True)
    s.notes[0].slide_to = None
    with pytest.raises(ValueError, match="滑音目标"):
        validate_edit(s.notes, previous.notes)
    s.notes[0].technique = None
    validate_edit(s.notes, previous.notes)
    assert s.notes[0].technique_source is None and s.notes[0].technique_confidence is None


def test_cursor_crossing_static_duplicates_and_gaps():
    sign = (10, 30, "hammer", 3, 9, 11, 0.89)
    frames = [tab_mutes.View(i * 0.05, 0, 50, 10 + i * 10, (), symbols=(sign, sign)) for i in range(3)]
    assert tab_symbols.decode(frames, 0, 0.1) == [Symbol("hammer", 3, 9, 11, 0, 0.25, 0.89)]
    assert not tab_symbols.decode(frames[:2], 0, 0.1)
    assert not tab_symbols.decode([replace(v, cursor=10) for v in frames], 0, 0.1)
    assert not tab_symbols.decode([replace(v, time=v.time * 6) for v in frames], 0, 0.1)
    assert not tab_mutes.techniques(frames, chain())


@pytest.mark.parametrize("gap", [13, 18])
@pytest.mark.parametrize("name", ["hammer", "pull", "slide", "palm_mute"])
def test_scaled_glyphs_including_double_digits(gap, name):
    labels, numbers = tab_symbols._templates(gap)
    if not numbers:
        pytest.skip("No local TrueType fonts")
    gray = np.full((gap * 12, gap * 16), 255, np.uint8)

    def ink(y, x, patch):
        h, w = patch.shape
        gray[y - h // 2 : y - h // 2 + h, x - w // 2 : x - w // 2 + w] = 255 - patch

    a, b = (11, 9) if name == "pull" else (9, 11)
    for x, fret in [(6 * gap, a), (8 * gap, b)]:
        ink(7 * gap, x, next(p for f, p in numbers if f == fret))
    ink(
        2 * gap, 7 * gap if name != "palm_mute" else 6 * gap, next(p for k, p, _ in labels if k == name)
    )
    sy = tab_symbols.read(gray, gap * 5, gap, 0, gray.shape[1], 7 * gap)
    assert any(
        k == name and string == 3 and fret == a and target == (-1 if name == "palm_mute" else b)
        for _, _, k, string, fret, target, _ in sy
    )


def test_no_digit_from_stem_or_parenthesized_cue():
    _, numbers = tab_symbols._templates(13)
    if not numbers:
        pytest.skip("No local TrueType fonts")
    row = np.zeros((15, 60), np.uint8)
    row[:, 6] = 255
    assert not tab_symbols._frets(row, numbers, 13)
    patch = next(p for f, p in numbers if f == 12)
    h, w = patch.shape
    row[1 : h + 1, 22 : 22 + w] = patch
    row[1:14, [20, 23 + w]] = 200
    assert not any(f == 12 for _, f, _ in tab_symbols._frets(row, numbers, 13))


def test_load_numeric_only_bounded_weights(tmp_path):
    dest = tmp_path / "m.npz"
    assert mute_model.load(dest) is None
    params = {name: np.ones(shape, dtype="f") for name, shape in mute_model.SHAPES.items()}
    for bad in [None, np.array([np.nan] * 7, "f"), np.ones(7, dtype="d"), np.zeros(8, "f")]:
        np.savez(dest, **(params if bad is None else {**params, "bias": bad}))
        dest.with_suffix(".sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest())
        assert (mute_model.load(dest) is not None) == (bad is None)
    dest.write_bytes(b"corrupt")
    assert mute_model.load(dest) is None
    dest.with_suffix(".sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest())
    assert mute_model.load(dest) is None


def test_quiet_string_model_without_pitched_notes(track, monkeypatch):
    s = Score(duration=1, bpm=120)
    monkeypatch.setattr(mute_model, "load", lambda: None)
    mutes.apply(s, track)
    assert not s.notes
    monkeypatch.setattr(mute_model, "load", lambda: object())
    hits = [(i * 0.125, np.r_[np.eye(6)[i], 1]) for i in range(6)]
    monkeypatch.setattr(mutes, "_quiet_attacks", lambda *a: hits)
    mutes.apply(s, track, detect_x=False)
    assert not s.notes
    mutes.apply(s, track)
    assert [n.string for n in s.notes] == list(range(1, 7))
    assert all(n.technique_source == "mute_model" and n.technique == "dead" for n in s.notes)


def test_model_width_and_occupied_strings():
    s = Score(duration=2, bpm=120, notes=[note(1, 5, 4, locked=True)])
    q = np.array([0, 0, 0, 0.02, 0.99, 0, 0.98])
    pending = [(0.25, 0.375, None, [3, 4, 5], (3, 4, 5))]
    mutes._scratches(s, pending, {0.25, 0.5, 0.75, 1}, None, {0.25: q})
    assert [(n.string, n.technique_source) for n in s.notes if n.technique == "dead"] == [
        (3, "mute_model")
    ]
    assert s.notes[0].locked and s.notes[0].fret == 5


def test_isolated_repeated_attacks_do_not_erase_protected_pitch(monkeypatch, track):
    rows = [note(i, 5) for i in range(6)]
    rows[0].locked = True
    rows[1].source = "manual"
    rows[2].technique = "palm_mute"
    rows[3].confidence = 0.92
    rows[4].source = "vision"
    rows[4].visual_evidence = "tip"
    score = Score(duration=1, bpm=120, beats=[0.25, 0.75], notes=rows)
    previous = score.model_copy(deep=True)
    monkeypatch.setattr(mute_model, "load", lambda: object())
    q = np.array([0, 0, 0.97, 0, 0, 0, 0.999])
    monkeypatch.setattr(mutes, "_quiet_attacks", lambda *args: [(n.start, q) for n in rows])
    mutes.apply(score, track)
    assert score.notes[:5] == previous.notes[:5]
    assert score.notes[-1].technique == "dead" and score.notes[-1].technique_source == "mute_model"
    Score.model_validate_json(score.model_dump_json())


def test_slide_target_may_vibrate_but_not_across_a_rest(track):
    s = chain()
    marks = [replace(HP[1], kind="slide"), Symbol("vibrato", 3, 9, None, 0.25, None, 0.84)]
    assert tab_apply.apply(s, marks, track) == 2
    assert slides(s.notes)["n0"].technique == "vibrato"
    s.notes[0].length = 0.125
    with pytest.raises(ValidationError, match="滑音"):
        Score.model_validate_json(s.model_dump_json())


@pytest.mark.parametrize("kind", ["slide", "hammer"])
def test_edit_other_endpoint_invalidates_automatic_evidence(track, kind):
    s = chain()
    assert tab_apply.apply(s, [replace(HP[1], kind=kind)], track) == 1
    previous = s.model_copy(deep=True)
    a, b, _ = s.notes
    edited, marked = (b, a) if kind == "slide" else (a, b)
    edited.fret += 1
    edited.pitch += 1
    assert marked.technique_source == "tab"
    validate_edit(s.notes, previous.notes)
    assert marked.technique_source is None and marked.technique_confidence is None
    assert marked.technique == kind


def test_two_peaks_in_one_octave_are_not_a_repeated_stroke():
    s = Score(duration=2, bpm=120)
    peaks = [(1, 0.46, 4), (1, 0.54, 4)]
    q = np.ones(7)
    mutes._scratches(s, [], {0, 2}, None, {0: q}, octaves=peaks)
    assert not s.notes
    mutes._scratches(s, [], {0, 2}, None, {0: q}, octaves=[*peaks, (1.5, 0.75, 4)])
    assert [(n.beat, n.string) for n in s.notes] == [(1, 4), (1.5, 4)]


def test_changing_string_of_short_resonance_releases_previous_reservation():
    rows = [note(i, 5, 3 if i == 0 else 2) for i in range(6)]
    rows[0].length = 0.75
    s = Score(duration=1, bpm=120, notes=rows)
    events = [(n.beat, n.start, np.r_[np.eye(6)[3 if i == 0 else 2], 1]) for i, n in enumerate(rows)]
    assert mutes._resolve_quiet(s, events, {n.id for n in rows}, None) == 6
    assert [n.string for n in s.notes] == [4, 3, 3, 3, 3, 3]
    Score.model_validate_json(s.model_dump_json())


def test_diagonal_direction_and_wave():
    y, x = np.mgrid[-9:10, :90]
    row = (255 * np.exp(-0.5 * ((y + x - 45) / 1.7) ** 2)).astype("uint8")
    assert tab_symbols._diagonal(row, 25, 65, True, 18)
    assert not tab_symbols._diagonal(row, 25, 65, False, 18)
    wave = (255 * np.exp(-0.5 * ((y - 2.34 * np.sin(x * 2 * np.pi / 12.6)) / 1.24) ** 2)).astype(
        "uint8"
    )
    assert any(kind == "vibrato" for kind, _, _ in tab_symbols._ornaments(wave, 18))


def test_bend_amount_needs_repeated_evidence(track):
    s = chain()
    s.notes = s.notes[:1]
    symbol = (10, 10, "bend_half", 3, 7, -1, 0.84)
    frames = [tab_mutes.View(i * 0.05, 0, 60, 10 + i * 10, (), symbols=(symbol,)) for i in range(3)]
    assert not tab_symbols.decode(frames[:2], 0, 0.1)
    assert tab_apply.apply(s, tab_symbols.decode(frames, 0, 0.1), track) == 1
    assert s.notes[0].bend_semitones == 1
    s.notes[0].technique = "slide"
    with pytest.raises(ValidationError, match="推弦"):
        Score.model_validate_json(s.model_dump_json())
