from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from backend.app import store
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import fretting, timbre, transcribe


def note(name="test", **kwargs):
    return Note(id=name, pitch=64, beat=0, length=1, start=0, end=0.4, **kwargs)


def weights(path, **overrides):
    def zeros(*shape):
        return np.zeros(shape, dtype=np.float32)

    params = {
        "version": 1,
        "mean": zeros(85),
        "std": np.ones(85, dtype=np.float32),
        "w1": zeros(85, 64),
        "w2": zeros(64, 6),
        "b1": zeros(64),
        "b2": np.array([0, 7, 0, 0, 0, 0], np.float32),
    }
    np.savez_compressed(path, **(params | overrides))


def test_pitch_mask_and_gain_invariant_features(tmp_path):
    y = np.sin(2 * np.pi * 330 * np.arange(5000) / timbre.SR)
    v = timbre.features(y, 64)
    assert v.shape == (85,) and np.isfinite(v).all()
    np.testing.assert_allclose(v, timbre.features(y * 0.25, 64), atol=1e-5)
    for samples, pitch in [(y, 39), (y, 89), (y[:300], 64), (np.zeros(4096), 64)]:
        assert timbre.features(samples, pitch) is None
    path = tmp_path / "net.npz"
    weights(path)
    features = np.tile(v, (49, 1))
    features[:, 0] = np.arange(40, 89)
    probabilities = timbre.predict(features, timbre.load(path))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    frets = features[:, :1] - STANDARD
    assert (probabilities[(frets < 0) | (frets > 24)] == 0).all()


def test_analysis_switch_and_physical_reservations(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DATA", tmp_path)
    (tmp_path / "weights").mkdir()
    weights(tmp_path / "weights/strings.npz")
    path = tmp_path / "tone.wav"
    sf.write(path, 0.4 * np.sin(2 * np.pi * 330 * np.arange(22050) / 22050), 22050)
    monkeypatch.setattr(transcribe, "_infer", lambda *_: [(0, 0.45, 64, 0.9, [])])

    def analyze(enabled):
        return transcribe.analyze(
            path,
            path,
            title="test",
            tuning=STANDARD,
            capo=0,
            bpm=96,
            meter=4,
            offset=0,
            mode="auto",
            string_model=enabled,
            progress=lambda *_: None,
        )

    assert timbre.available()
    on = analyze(True)
    with patch.object(timbre, "load", side_effect=AssertionError):
        off = analyze(False)
    a, b = on.notes[0], off.notes[0]
    assert a.string_scores[1] > 0.9 and a.string == 2 and b.string == 1 and b.string_scores is None
    assert (a.pitch, a.start, a.end, a.confidence) == (b.pitch, b.start, b.end, b.confidence)
    on.notes.append(note("reserved", locked=True, string=2, fret=5))
    fretting.assign(on)
    assert a.string and a.string != 2 and on.notes[1].string == 2
    assert not list(
        timbre.extract(
            path, [on.notes[1], note(source="manual"), note().model_copy(update={"end": 0.02})]
        )
    )


def test_missing_incompatible_and_corrupt_models_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DATA", tmp_path)
    (tmp_path / "weights").mkdir()
    path = tmp_path / "weights/strings.npz"
    for case in ("missing", "truncated", "wrong_version", "nonfinite", "wrong_shape"):
        if case == "truncated":
            path.write_bytes(b"PK\x03\x04incomplete")
        elif case == "wrong_version":
            weights(path, version=99)
        elif case == "nonfinite":
            weights(path, w2=np.full((64, 6), np.nan, dtype=np.float32))
        elif case == "wrong_shape":
            weights(path, b2=np.zeros(4, dtype=np.float32))
        assert not timbre.available()
        s = Score(duration=1, notes=[note()])
        timbre.score_strings(s, Path("unused"))
        assert s.notes[0].string_scores is None and "未加载" in s.warnings[0]


def test_capo_alternate_tunings_and_legacy_scores():
    with patch.object(timbre, "load", side_effect=AssertionError):
        for s in (
            Score(duration=1, capo=1, notes=[note()]),
            Score(duration=1, tuning=[*STANDARD[:-1], 38], notes=[note()]),
        ):
            timbre.score_strings(s, Path("unused"))
            assert s.warnings and s.notes[0].string_scores is None
    for scores in ([0] * 6, [0.2] * 5, [1.2, -0.2, 0, 0, 0, 0]):
        with pytest.raises(ValidationError):
            note(string_scores=scores)
    with pytest.raises(ValidationError):
        note(visual_evidence="tip", string=1, fret=0)
    assert Note.model_validate(note().model_dump(exclude_none=True)).string_scores is None
