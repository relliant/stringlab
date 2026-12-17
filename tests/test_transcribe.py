from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.app.domain.score import Note, Position, Score
from backend.app.pipeline import fretting, transcribe

TUNING = [64, 59, 55, 50, 45, 40]


def note(id, pitch, start, end, **kw):
    return Note(
        id=id, pitch=pitch, start=start, end=end, beat=start * 2, length=(end - start) * 2, **kw
    )


def test_fretting_locked_sustain_and_reuse():
    locked = note(
        "locked", 64, 0, 2, string=1, fret=0, locked=True, candidates=[Position(string=1, fret=0)]
    )
    score = Score(duration=4, notes=[locked, note("other", 64, 1, 1.5), note("later", 64, 2, 3)])
    assert fretting.assign(score) is None
    assert (locked.string, locked.fret) == (1, 0)
    assert (score.notes[1].string, score.notes[1].fret) != (1, 0)
    assert (score.notes[2].string, score.notes[2].fret) == (1, 0)
    assert Position(string=1, fret=0) in score.notes[1].candidates
    fretting.assign(score)
    Score.model_validate_json(score.model_dump_json())


def test_capo_nonstandard_and_unplayable():
    score = Score(
        duration=2,
        tuning=[62, 57, 53, 48, 43, 38],
        capo=2,
        notes=[note("a", 64, 0, 0.4), note("b", 20, 0.5, 0.9)],
    )
    fretting.assign(score)
    assert Position(string=1, fret=0) in score.notes[0].candidates
    assert score.notes[1].string is None
    assert score.warnings
    Score.model_validate_json(score.model_dump_json())


def _wav(path: Path, seconds: float, *, silent=False):
    sr = 22050
    t = np.arange(round(sr * seconds)) / sr
    y = np.zeros_like(t)
    if not silent:
        active = t >= 0.1
        x = t[active] - 0.1
        y[active] = (
            0.35
            * np.exp(-x * 0.8)
            * (np.sin(2 * np.pi * 329.6276 * x) + 0.3 * np.sin(2 * np.pi * 659.255 * x))
        )
    sf.write(path, y, sr)


def _analyze(path, **kw):
    args = {
        "title": "合成音",
        "mode": "solo",
        "tuning": TUNING,
        "capo": 0,
        "bpm": 120,
        "meter": 4,
        "offset": None,
        "progress": lambda *_: None,
    }
    args.update(kw)
    return transcribe.analyze(path, path, **args)


def test_real_basic_pitch_short_audio_and_tail(tmp_path):
    path = tmp_path / "short.wav"
    _wav(path, 1.2)
    progress = []
    score = _analyze(path, progress=lambda n, msg: progress.append(n))
    assert any(n.pitch == 64 and n.start < 0.3 and n.end > 0.5 for n in score.notes)
    assert all(35 <= n <= 78 for n in progress)
    assert progress == sorted(progress)
    assert Score.model_validate_json(score.model_dump_json()) == score


def test_silence_warns_and_cancellation_propagates(tmp_path):
    path = tmp_path / "silence.wav"
    _wav(path, 0.4, silent=True)
    score = _analyze(path, bpm=None, mode="chords")
    assert not score.notes and score.warnings

    def cancel(*_):
        raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        _analyze(path, progress=cancel)


def test_chunk_sustain_is_joined(tmp_path, monkeypatch):
    path = tmp_path / "long.wav"
    _wav(path, 17)
    monkeypatch.setattr(transcribe, "_note_creation", lambda: None)
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda *a, **kw: None)
    calls = iter([[(14.0, 16.0, 64, 0.8, None)], [(0.0, 2.5, 64, 0.8, None)]])
    monkeypatch.setattr(transcribe, "_infer", lambda *args: next(calls))
    score = _analyze(path)
    assert len(score.notes) == 1
    assert score.notes[0].start == pytest.approx(14)
    assert score.notes[0].end == pytest.approx(16.5)


def test_very_short_silent_wav(tmp_path):
    path = tmp_path / "tiny.wav"
    _wav(path, 0.01, silent=True)
    score = _analyze(path)
    assert score.duration == pytest.approx(0.01, abs=1 / 22050)
    assert not score.notes and score.warnings


def test_nonfinite_model_output_rejected():
    class BadSession:
        def run(self, *_):
            return [np.full((1, 172, 88), np.nan), np.zeros((1, 172, 88)), np.zeros((1, 172, 264))]

    with pytest.raises(ValueError, match="无效"):
        transcribe._infer(np.ones(22050, dtype=np.float32), BadSession(), None)


def test_technique_requires_evidence():
    assert transcribe._technique(None) is None
    assert transcribe._technique([0] * 10) is None
    assert transcribe._technique([0] * 6 + [1] * 6 + [2] * 6 + [3] * 6) == "bend"
