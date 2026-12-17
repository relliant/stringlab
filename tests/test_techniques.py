import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from backend.app.domain.legato import links, validate_edit
from backend.app.domain.score import Note, Score
from backend.app.pipeline import legato, mutes, strokes
from backend.app.pipeline.transcribe import _technique
from backend.app.services import phrase, qwen
from backend.app.worker import merge_region


def chain(*, marked=True):
    notes = [
        Note(
            id=f"n{i}",
            pitch=64 + fret,
            beat=i * 0.5,
            length=0.5,
            start=0.2 * (i + 1),
            end=0.2 * (i + 2),
            string=1,
            fret=fret,
            technique=[None, "hammer", "pull"][i] if marked else None,
        )
        for i, fret in enumerate([0, 2, 0])
    ]
    return Score(duration=1, bpm=150, notes=notes)


@pytest.mark.parametrize(
    "change", ["slide", "bend", "dead", "rest", "overlap", "pitch", "string", "id"]
)
def test_sources_must_be_adjacent_and_identifiable(change):
    a, b, c = chain().notes
    assert links([c, a, b]) == {b.id: a, c.id: b}
    if change in ("slide", "bend", "dead"):
        a.technique = change
    elif change == "rest":
        a.length -= 0.02
    elif change == "overlap":
        a.length += 0.02
    elif change == "pitch":
        a.fret, a.pitch = b.fret, b.pitch
    elif change == "string":
        a.string, a.fret = 2, 5
    else:
        b.legato_from = "missing"
    assert b.id not in links([a, b, c])


def test_protect_legacy_and_explicit_ids_and_keep_unknown_old_marks_readable():
    original = chain()
    saved = original.model_copy(deep=True)
    validate_edit(saved.notes, original.notes)
    assert [n.legato_from for n in saved.notes] == [None, "n0", "n1"]
    for previous in (original, saved):
        swapped = previous.model_copy(deep=True)
        swapped.notes[0].id = "replacement"
        swapped.notes[1].legato_from = None
        with pytest.raises(ValueError, match="来源音"):
            validate_edit(swapped.notes, previous.notes)
        with pytest.raises(ValueError, match="击勾弦"):
            validate_edit(swapped.notes[1:], previous.notes)
    orphan = chain().notes[1:]
    validate_edit(orphan, [n.model_copy() for n in orphan])
    assert orphan[0].legato_from is None
    with pytest.raises(ValidationError):
        Note.model_validate({**saved.notes[0].model_dump(), "legato_from": "n0"})
    with pytest.raises(ValidationError):
        Note.model_validate({**saved.notes[1].model_dump(), "technique_confidence": 1.1})


def test_legato_capo_direction_and_intervening_note():
    s = chain()
    s.tuning[0] -= 2
    s.capo = 2
    s.notes[1].legato_from = "n0"
    validate_edit(s.notes, [])
    assert len(links(Score.model_validate_json(s.model_dump_json()).notes)) == 2
    block = s.notes[0].model_copy(
        update={"id": "mute", "technique": "dead", "beat": 0.25, "length": 0.25}
    )
    assert "n1" not in links([*s.notes, block])


def test_region_and_ai_reserve_whole_chain():
    s = chain()
    validate_edit(s.notes, [])
    _, _, window, _, _ = phrase._window(s, "n0")
    assert all(n.locked for n in window)
    assert not any(n.locked for n in s.notes)
    for n in s.notes:
        with pytest.raises(ValueError, match="击勾弦"):
            qwen.advise(s, qwen.Request(note_id=n.id))
    for locked in (False, True):
        base = s.model_copy(deep=True)
        base.notes[1].locked = locked
        before = base.model_dump()
        merged = merge_region(base, chain(marked=False), [0, 1] if locked else [0.3, 0.51])
        assert merged.model_dump() == before


def signal(repick):
    sr = legato.RATE
    time = np.arange(sr) / sr
    wave = np.zeros(sr)
    rng = np.random.default_rng(5)
    for i, fret in enumerate([0, 2, 0]):
        t = time - 0.2 * (i + 1)
        active = (t >= 0) & (t < 0.2)
        w = np.maximum(t, 0)
        phase = 2 * np.pi * 440 * 2 ** ((64 + fret - 69) / 12) * w
        tone = 0.22 * np.sin(phase) + 0.11 * np.sin(2 * phase) + 0.05 * np.sin(7 * phase)
        wave += active * tone * np.exp(-3 * w)
        wave += active * 0.22 * rng.normal(size=len(t)) * np.exp(-w / 0.012) * (i == 0 or repick)
    return wave


@pytest.mark.parametrize("repick", [True, False])
def test_acoustic_exchange_and_new_pick_are_distinct(tmp_path, repick):
    path = tmp_path / "guitar.wav"
    sf.write(path, signal(repick), legato.RATE)
    s = chain(marked=False)
    assert legato.apply(s, path) == (0 if repick else 2)
    if not repick:
        assert [n.technique for n in s.notes] == [None, "hammer", "pull"]
        assert len(links(s.notes)) == 2
        assert all(n.technique_confidence and n.legato_from for n in s.notes[1:])
        assert legato.apply(s, path) == 0
    assert _technique([0] * 15 + [6] * 5 + [0]) is None


def test_automatic_links_never_override_fixed_attacks(tmp_path):
    path = tmp_path / "chain.wav"
    sf.write(path, signal(False), legato.RATE)
    for fixed in [{"locked": True}, {"source": "manual"}, {"technique": "bend"}]:
        s = chain(marked=False)
        s.notes[1] = s.notes[1].model_copy(update=fixed)
        assert legato.apply(s, path) == 0
    assert legato.apply(chain(marked=False), path, [0.3, 0.55]) == 0


def test_sweep_guesses_are_distinct_from_fallback_strings():
    a = chain(marked=False).notes[0]
    a.length, a.end = 2, 0.95
    s = Score(duration=1, notes=[a], bpm=150)
    strokes.apply(
        s, {0.5: (1, 2, 3, 4), 1: (1, 2, 3, 4)}, {}, audio={0.5: 0.2, 1: 0.4}, sweeps={0.5: (1, 2, 3)}
    )
    assert [(n.beat, n.string) for n in s.notes if n.technique == "dead"] == [
        (0.5, 2),
        (0.5, 3),
        (1, 2),
    ]
    assert a.length == 2
    assert all(n.technique_confidence for n in s.notes if n.technique == "dead")


def test_isolated_palm_mute_preserves_pitch_and_rejects_unrelated_string(tmp_path):
    path = tmp_path / "single.wav"
    t = np.arange(22050) / 22050 - 0.2
    phase = 2 * np.pi * 330 * t
    y = (t >= 0) * (
        0.2 * np.sin(phase) * np.exp(-np.maximum(0, t) / 0.06)
        + (0.16 * np.sin(phase * 2) + 0.13 * np.sin(phase * 5)) * np.exp(-np.maximum(0, t) / 0.015)
    )
    sf.write(path, y, 22050)
    n = chain(marked=False).notes[0]
    n.end = 0.56
    other = n.model_copy(update={"id": "other", "string": 5, "pitch": 45})
    s = Score(duration=1, notes=[n, other])
    mutes.apply(s, path)
    assert (n.technique, n.pitch, n.string, n.fret) == ("palm_mute", 64, 1, 0)
    assert other.technique is None
