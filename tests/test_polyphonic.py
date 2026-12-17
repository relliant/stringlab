from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from backend.app import store
from backend.app.domain.score import STANDARD
from backend.app.pipeline import polyphonic as poly
from backend.app.pipeline import transcribe as tr


def activations(n):
    return {
        name: np.zeros((n, width), np.float32)
        for name, width in [("onset", 88), ("note", 88), ("contour", 264)]
    }


def test_dense_features_use_actual_frame_times_and_tail_padding():
    times = np.array([0, 0.008, 0.25, 0.5, 0.69])
    y = np.zeros(poly.SR // 2, np.float32)
    y[poly.SR // 4] = 0.5
    output = activations(len(times))
    output["note"][1, 64 - 21] = 0.75
    x = poly.features(y, output, times, 21)
    assert x.shape == (22, 5, 54) and x.dtype == np.float32 and np.isfinite(x).all()
    assert x[0, 1, 64 - poly.LOW] == 0.75
    assert x[9, :, 0].argmax() == 2
    assert poly.features(y, {}, times[:0], 21).shape == (22, 0, 54)


def maps():
    times = np.arange(120) / 100
    y = np.sin(2 * np.pi * 330 * np.arange(poly.SR) / poly.SR).astype(np.float32)
    return y, times, np.zeros((2, len(times), 54), np.float32)


def pluck(m, pitch, row, end, probability=0.98):
    m[0, row, pitch - poly.LOW] = probability
    m[1, row:end, pitch - poly.LOW] = 0.86


def test_two_pitch_heads_recover_a_chord_without_base_candidates_and_ignore_padding():
    y, t, m = maps()
    pluck(m, 48, 10, 48)
    pluck(m, 64, 10, 38)
    pluck(m, 67, 20, 21)
    pluck(m, 71, 80, 120)
    pluck(m, 78, 101, 117)
    events = poly.fuse(y, t, m, [])
    assert [n[:3] for n in events] == [(0.10, 0.48, 48), (0.10, 0.38, 64), (0.8, 1, 71)]
    assert not poly.fuse(y * 0, t, m, [])
    assert not poly.fuse(y[:10], t, m, [])


def test_deduplication_keeps_original_bends_and_rejects_unconfirmed_repluck(monkeypatch):
    y, t, m = maps()
    old = [(0.115, 0.9, 64, 0.87, [1, 2, 3])]
    pluck(m, 64, 10, 47)
    pluck(m, 64, 47, 80)
    pluck(m, 83, 12, 31, 0.95)  # simultaneous upper partial
    monkeypatch.setattr(tr, "_attack", lambda *_: (1.0, 1.0, False))
    assert poly.fuse(y, t, m, old) == old
    monkeypatch.setattr(tr, "_attack", lambda *_: (1.0, 1.0, True))
    events = poly.fuse(y, t, m, old)
    assert events[0] == (0.115, 0.47, 64, 0.87, [1, 2, 3]) and events[1][:3] == (0.47, 0.8, 64)
    assert old[0][1] == 0.9


def test_weaker_peak_requires_a_separate_nearby_occurrence_and_new_attack(monkeypatch):
    y, t, m = maps()
    pluck(m, 64, 40, 50, 0.91)
    pluck(m, 64, 65, 79, 0.91)
    old = [(0.2, 0.3, 64, 0.72, None)]
    monkeypatch.setattr(tr, "_attack", lambda *_: (2.0, 2.0, False))
    assert [n[0] for n in poly.fuse(y, t, m, old)] == [0.2, 0.4]
    monkeypatch.setattr(tr, "_attack", lambda *_: (1.0, 1.0, False))
    assert poly.fuse(y, t, m, old) == old


def test_short_run_survives_low_sustain_even_with_overlapping_decay():
    y, t, m = maps()
    old = [(0.2, 0.34, 68, 0.48, None), (0.30, 0.44, 66, 0.31, None), (0.40, 0.53, 64, 0.37, None)]
    assert poly.fuse(y, t, m, old) == old
    assert not tr.rapid_notes(old)


def test_low_confidence_peak_cannot_split_a_long_compressed_tone(monkeypatch):
    y, t, m = maps()
    old = [(0.02, 1.1, 40, 0.65, None)]
    monkeypatch.setattr(tr, "_attack", lambda *_: (2.0, 1.5, True))
    pluck(m, 40, 12, 100, 0.925)
    assert poly.fuse(y, t, m, old) == old


def test_added_pitches_respect_tuning_and_require_support_near_media_edge():
    y, t, m = maps()
    pluck(m, 38, 50, 80)
    pluck(m, 56, 4, 22, 0.94)
    assert poly.fuse(y, t, m, [], playable=set(range(40, 89))) == []
    assert [n[2] for n in poly.fuse(y, t, m, [], playable=set(range(38, 89)))] == [38]


def test_only_weak_notes_without_onset_or_sustain_support_are_rejected():
    y, t, m = maps()
    old = [
        (0.2, 0.3, 40, 0.54, None),
        (0.2, 0.3, 51, 0.65, None),
        (0.2, 0.3, 56, 0.4, None),
        (0.2, 0.3, 92, 0.4, None),
    ]
    m[1, 20:35, 56 - poly.LOW] = 0.9
    assert poly.fuse(y, t, m, old) == old[1:]


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.01, 1.01, 0.5])
def test_model_output_rejects_invalid_and_constant_maps(value):
    model = Mock()
    model.run.return_value = [np.full((1, 2, 10, 54), value, np.float32)]
    with pytest.raises(poly.PredictionError):
        poly._run(model, np.zeros((22, 10, 54), np.float32))


def test_loader_ignores_bad_size_invalid_graph_and_wrong_contract(tmp_path, monkeypatch):
    import onnxruntime as ort

    path = tmp_path / poly.NAME
    assert poly.load(path) is None
    for data in (b"", b"bad graph", b"0" * (2**20 + 1)):
        path.write_bytes(data)
        assert poly.load(path) is None
    fake = Mock()
    fake.get_inputs.return_value = [Mock(name="other")]
    fake.get_outputs.return_value = [Mock()]
    monkeypatch.setattr(ort, "InferenceSession", Mock(return_value=fake))
    path.write_bytes(b"incompatible graph")
    assert poly.load(path) is None and not fake.run.called


def test_runtime_failure_returns_same_notes_as_switch_off(tmp_path, monkeypatch):
    path = tmp_path / "tone.wav"
    sf.write(path, maps()[0], poly.SR)
    monkeypatch.setattr(store, "DATA", tmp_path)
    fake = Mock()
    fake.run.side_effect = RuntimeError("invalid graph execution")
    loader = Mock(return_value=fake)
    monkeypatch.setattr(poly, "load", loader)

    def run(enabled):
        return tr.analyze(
            path,
            path,
            title="test",
            meter=4,
            bpm=96,
            mode="auto",
            offset=0,
            tuning=STANDARD,
            capo=0,
            string_model=False,
            polyphonic_model=enabled,
            progress=lambda *_: None,
        )

    baseline = run(False)
    assert not loader.called
    fallback = run(True)
    assert fake.run.call_count == 1 and fallback.notes == baseline.notes and baseline.notes
    assert any("多音模型运行异常" in w for w in fallback.warnings)
    loader.return_value = None
    missing = run(True)
    assert missing.notes == baseline.notes and any("多音模型未加载" in w for w in missing.warnings)
