import numpy as np
import pytest
import soundfile as sf

from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import attacks, transcribe
from backend.benchmark_attacks import categories, distort


def model():
    weights = {k: np.zeros(shape, "f") for k, shape in attacks._MODEL_SHAPES.items()}
    weights["std"][:] = 1
    weights["b2"][:] = 3
    return weights


def example():
    t = np.arange(22050) / 22050
    y = (np.sin(2 * np.pi * 220 * t) * (t >= 0.5)).astype("f")
    output = {
        k: np.zeros((100, 264 if k == "contour" else 88), "f") for k in ("onset", "note", "contour")
    }
    output["onset"][50, 36] = 0.75
    output["note"][50:54, 36] = 0.29
    return y, output, np.arange(100) / 100


def test_short_weak_attack_needs_local_evidence_and_never_duplicates():
    y, o, t = example()
    rows, cols, x = attacks.candidates(y, o, t, 21)
    assert list(rows) == [50] and list(cols) == [36] and x.shape == (1, 43) and np.isfinite(x).all()
    found = attacks.refine(y, o, t, 21, [], model())
    assert len(found) == 1 and found[0][:3] == (0.5, 0.54, 57)
    assert attacks.refine(y, o, t, 21, found, model()) == found
    assert not attacks.refine(y * 0, o, t, 21, [], model())
    o["onset"][:] = 0
    assert not attacks.refine(y, o, t, 21, [], model())


def test_only_real_repluck_splits_sustain():
    y, o, t = example()
    held = (0.1, 0.9, 57, 0.8, None)
    ring = np.sin(2 * np.pi * 220 * np.arange(22050) / 22050).astype("f")
    assert attacks.refine(ring, o, t, 21, [held], model()) == [held]
    split = attacks.refine(ring + y * 2, o, t, 21, [held], model())
    assert len(split) == 2 and split[0][1] == split[1][0] == 0.5


@pytest.mark.parametrize("change", ["steady", "mute", "phase", "strong", "quick"])
def test_distorted_sustain_does_not_hide_a_new_pluck(change):
    t = np.arange(5 * 22050) / 22050
    phase = np.pi * (t >= 2) if change == "phase" else 0
    wave = np.tanh(4 * np.sin(2 * np.pi * 220 * t + phase))
    if change == "mute":
        wave[(t > 1.96) & (t < 2)] = 0
    first = 1.88 if change == "quick" else 0
    onset = 0.93 if change == "strong" else 0.65
    events = [(first, 2, 57, 0.72, None, 0.91, 0.8), (2, 5, 57, 0.72, None, onset, 0.8)]
    assert len(transcribe._refine_attacks(wave, events)) == 2
    results = transcribe._refine_attacks(wave, events, review_sustains=True)
    assert len(results) == (1 if change == "steady" else 2)
    assert results[0][0] == first and results[-1][1] == events[-1][1]


def test_model_archive_validation_and_bad_weights(tmp_path):
    dest = tmp_path / "attacks.npz"
    assert attacks.load(dest) is None
    dest.write_bytes(b"broken")
    assert attacks.load(dest) is None
    w = model()
    np.savez(dest, version=1, **w)
    assert attacks.load(dest) is not None
    for key, value in [
        ("std", np.zeros(43, "f")),
        ("w1", np.full((43, 48), np.nan, "f")),
        ("b2", np.zeros(2, "f")),
    ]:
        np.savez(dest, version=1, **{**w, key: value})
        assert attacks.load(dest) is None
    np.savez(dest, version=2, **w)
    assert attacks.load(dest) is None


def test_quick_pickup_preserves_first_attack_and_explicit_beat(tmp_path, monkeypatch):
    wav = tmp_path / "run.wav"
    sf.write(wav, np.full(22050, 0.01, "f"), 22050)
    events = [(0.1 + i * 0.1, 0.19 + i * 0.1, 50 + i, 0.9, None) for i in range(5)]
    assert not transcribe.rapid_notes(events[:3])
    assert not transcribe.rapid_notes([(a, a + 0.5) for a, *_ in events])
    monkeypatch.setattr(transcribe, "_infer", lambda *_: events)
    monkeypatch.setattr(
        transcribe, "_rhythm", lambda *_: (90.0, [0.23, 0.896], np.zeros((12, 5)), 0.05, 0.01)
    )

    def run(offset):
        return transcribe.analyze(
            wav,
            wav,
            title="run",
            mode="solo",
            tuning=STANDARD,
            capo=0,
            bpm=90,
            meter=4,
            offset=offset,
            progress=lambda *_: None,
            string_model=False,
        )

    score = run(None)
    assert score.beats[0] == pytest.approx(0.1)
    assert len({n.beat for n in score.notes}) == 5
    assert [n.start for n in score.notes] == [e[0] for e in events]
    assert run(0.23).beats[0] == 0.23


def test_reference_subsets_and_drive_preserve_audio_timing(tmp_path):
    wav = tmp_path / "run.wav"
    dest = tmp_path / "distorted.wav"
    y, _, _ = example()
    sf.write(wav, y, 22050)
    distort(wav, dest)
    samples, sr = sf.read(dest)
    assert sr == 22050 and len(samples) == len(y) and abs(samples).max() <= 0.651
    truth = Score(
        duration=1,
        notes=[
            Note(
                id=str(i),
                pitch=STANDARD[i],
                start=t,
                end=t + 0.1,
                beat=t,
                length=0.1,
                string=i + 1,
                fret=0,
            )
            for i, t in enumerate([0.2, 0.215, 0.25, 0.375])
        ],
    )
    groups = categories(truth, wav)
    assert groups["strum"] == {"0", "1", "2"} and groups["fast"] == {"3"} and len(groups["weak"]) == 1
