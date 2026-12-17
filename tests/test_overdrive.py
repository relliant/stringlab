import itertools
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from backend import benchmark_attacks
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import overdrive as drive
from backend.app.pipeline import polyphonic, transcribe


def audio():
    t = np.arange(2 * drive.SR) / drive.SR
    return np.tanh((2 + 1.5 * np.sin(2 * np.pi * t)) * np.sin(2 * np.pi * 147 * t)).astype(np.float32)


def maps():
    times = np.arange(220) * 0.01
    return times, np.zeros((2, len(times), len(polyphonic.PITCHES)), np.float32)


def test_crest_gate_excludes_silence_and_is_invariant_to_gain():
    y = audio()
    assert drive.compressed(y) and drive.compressed(y * 0.08)
    assert not drive.compressed(y[:500])
    assert not drive.compressed(np.zeros_like(y))
    rng = np.random.default_rng(1)
    assert not drive.compressed(rng.normal(size=len(y)))


@pytest.mark.parametrize("rate", [drive.SR, 44100])
def test_saturation_requires_flattened_waveform_and_broad_spectrum(rate):
    noise = np.random.default_rng(5).normal(size=rate * 2).astype("f")
    clipped = np.tanh(3 * noise)
    tone = np.sin(2 * np.pi * 220 * np.arange(len(noise)) / rate)
    assert drive.saturation(clipped, rate) == drive.saturation(0.02 * clipped, rate) == 1
    for clean in (noise, tone, clipped[:200], np.zeros_like(noise)):
        assert drive.saturation(clean, rate) < 0.5


def test_only_separated_lead_can_use_secondary_clipping_gate(monkeypatch):
    model = object()
    lead, bus = drive.Specialist(model, separated=True), drive.Specialist(model)
    predict = Mock(side_effect=polyphonic.PredictionError("failure on lead"))
    monkeypatch.setattr(polyphonic, "predict", predict)
    monkeypatch.setattr(drive, "compressed", lambda y: False)
    confidence = Mock(side_effect=[0.9, 1.0])
    monkeypatch.setattr(drive, "saturation", confidence)
    for decoder in (bus, lead, lead):
        assert decoder.review(audio(), None, None, 0, [], None) is None
    assert confidence.call_count == 2 and predict.call_count == 1
    assert lead.failed and not bus.failed


def test_pick_between_confirmed_attacks_releases_the_previous_note(monkeypatch):
    times, values = maps()
    col = 40 - drive.LOW
    values[0, [20, 30, 50, 60], col] = 0.99
    values[0, 40, col] = 0.5
    values[1, 20:72, col] = 0.95
    flux = np.zeros(len(times))
    flux[40] = 1.5
    monkeypatch.setattr(drive, "_attack_flux", lambda y, t: flux[: len(t)])
    events = drive.decode(audio(), times, values, [], {40})
    assert [n[0] for n in events] == pytest.approx([0.2, 0.3, 0.4, 0.5, 0.6])
    assert 0 < events[2][3] <= 0.55
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(events))


@pytest.mark.parametrize(
    "block", ["none", "weak", "silent", "held", "chord", "moving", "near", "range", "edge", "few"]
)
def test_pick_requires_an_independent_attack_in_a_run(monkeypatch, block):
    times, values = maps()
    times = times[:100]
    col = 40 - drive.LOW
    row = {"near": 33, "edge": 97}.get(block, 40)
    values[0, row, col] = 0.29 if block == "weak" else 0.9
    values[1, :, col] = 0.5 if block == "silent" else 0.95
    flux = np.zeros(len(times))
    flux[row] = 0 if block == "held" else 2
    monkeypatch.setattr(drive, "_attack_flux", lambda y, t: flux)
    events = []
    for i, t in enumerate([0.2, 0.3, 0.5, 0.6]):
        events.append((t, t + 0.1, 40 + (i if block == "moving" else 0), 0.6, None))
        if block == "chord":
            events.append((t, t + 0.1, 52, 0.6, None))
    if block == "few":
        events.pop()
    playable = {41} if block == "range" else {40}
    events = drive._picking(audio(), times, *values[:, :100], events, playable)
    if block == "none":
        assert len(events) == 1 and events[0][:4] == pytest.approx((0.4, 2.0, 40, 0.55))
    else:
        assert not events


def test_specialist_failure_does_not_retry_every_chunk(monkeypatch):
    predict = Mock(side_effect=polyphonic.PredictionError("bad graph"))
    monkeypatch.setattr(polyphonic, "predict", predict)
    model = drive.Specialist(object())
    for y in (np.zeros_like(audio()), audio(), audio()):
        assert model.review(y, None, None, 21, [], None) is None
    assert model.failed and predict.call_count == 1


def test_harmonic_veto_legitimate_octave_and_unplayable_peaks():
    times, values = maps()
    col = 40 - drive.LOW
    for interval in (0, 5, 12, 19, 28):
        values[0, 50, col + interval] = 0.95
        values[1, 50:150, col + interval] = 0.9
    values[0, 202, col] = 1
    curve = [0, 1, 2, 3]
    base = [(0.49, 1.41, 40, 0.7, curve), (0.51, 1.2, 52, 0.67, None)]
    events = drive.decode(audio(), times, values, base, {40, 52, 59, 68})
    assert [e[2] for e in events] == [40, 52]
    assert events[0][4] is curve and events[0][0] == 0.49
    assert events[1][0] == 0.51


@pytest.mark.parametrize("evidence", ["continuous", "mute", "peak", "release"])
def test_merge_only_an_uninterrupted_swell(evidence):
    times, values = maps()
    col = 59 - drive.LOW
    values[0, 2, col] = 0.88
    values[0, 18, col] = 0.98 if evidence == "peak" else 0.94
    values[1, :192, col] = 0.97
    y = np.full(2 * drive.SR, 0.5, dtype=np.float32)
    if evidence == "mute":
        y[3350:3900] = 0
    if evidence == "release":
        values[1, 12:17, col] = 0
    notes = [(0.02, 0.18, 59, 0.7, [1, 2]), (0.18, 1.8, 59, 0.6, None)]
    events = drive.decode(y, times, values, notes, {59})
    assert len(events) == (1 if evidence == "continuous" else 2)
    assert events[0][4] == [1, 2] and events[-1][1] >= 1.9
    if len(events) > 1:
        assert events[0][1] <= events[1][0]


def test_rapid_picking_is_preserved_without_inventing_extra_strikes():
    times, values = maps()
    notes = []
    for row in [20, 30, 40, 50]:
        values[0, row, 64 - drive.LOW] = 0.82
        values[1, row : row + 8, 64 - drive.LOW] = 0.9
        notes.append((row / 100, (row + 8) / 100, 64, 0.5, None))
    assert drive.decode(audio(), times, values, notes, {64}) == notes


def test_only_inferred_sustain_is_shortened_by_repeated_strums():
    events = [
        (t, 1.5, pitch, 0.64, None)
        for t, chord in [(0, (40, 55)), (0.3, (50, 60)), (0.6, (45, 64))]
        for pitch in chord
    ]
    inferred = {(0, 55), (0.3, 60)}
    assert drive._release_strums(events[:4], inferred) == events[:4]
    result = drive._release_strums(events.copy(), inferred)
    assert [n[1] for n in result] == [1.5, 0.3, 1.5, 0.6, 1.5, 1.5]


def test_flux_is_finite_gain_invariant_and_excludes_silence():
    times = np.arange(0, 2, 0.01)
    flux = drive._attack_flux(audio(), times)
    assert len(flux) == len(times) and np.isfinite(flux).all() and max(flux) > 0
    np.testing.assert_allclose(flux, drive._attack_flux(audio() * 0.125, times), atol=1e-5)
    assert not drive._attack_flux(np.zeros_like(audio()), times).any()


@pytest.mark.parametrize(
    "block", ["none", "sparse", "quiet", "weak", "no_rise", "out_of_range", "duplicate"]
)
def test_weak_melody_requires_spectral_and_pitch_evidence(monkeypatch, block):
    times, values = maps()
    for row in [10, 35, 60, 110, 135, 160][: 5 if block == "sparse" else 6]:
        values[0, row, 52 - drive.LOW] = 0.98
        values[1, row : row + 10, 52 - drive.LOW] = 0.9
    col = 64 - drive.LOW
    values[0, 85, col] = 0.85
    values[1, 85:100, col] = 0.4 if block == "weak" else 0.95
    if block == "duplicate":
        values[0, 77, col] = 0.99
        values[1, 77:85, col] = 0.9
    monkeypatch.setattr(
        drive, "_attack_flux", lambda y, t: np.full(len(t), 0.1 if block == "quiet" else 1.1)
    )
    monkeypatch.setattr(transcribe, "_attack", lambda *args: (1, 1, block != "no_rise"))
    curve = [1, 2]
    events = drive.decode(
        audio(),
        times,
        values,
        [(0.85, 0.98, 64, 0.77, curve)],
        {52} if block == "out_of_range" else {52, 64},
    )
    recovered = [e for e in events if e[2] == 64 and abs(e[0] - 0.85) < 0.01]
    if block == "none":
        assert len(recovered) == 1 and recovered[0][1] == 0.98 and recovered[0][4] is curve
        assert recovered[0][3] <= 0.6
    else:
        assert not recovered


def test_chord_recovery_needs_a_repeated_voice_and_keeps_one_peak(monkeypatch):
    times, values = maps()
    for row in (10, 50, 90, 130):
        for pitch in (45, 64, 55, 50):
            col = pitch - drive.LOW
            values[0, row, col] = (
                (0.87 if pitch == 55 else 0.78) if row == 90 and pitch in (55, 50) else 0.99
            )
            values[1, row - 5 : row + 12, col] = 0.9
    # Octave of a strong lower voice, an unseen inner voice, and an isolated
    # peak in the gap must not take the place of the repeated 55.
    for row, pitch in [(90, 57), (90, 54), (70, 55)]:
        values[0, row, pitch - drive.LOW] = 0.91
        values[1, row - 5 : row + 10, pitch - drive.LOW] = 0.9
    monkeypatch.setattr(drive, "_attack_flux", lambda y, t: np.full(len(t), 1.5))
    events = drive.decode(audio(), times, values, [], set(range(40, 89)))
    assert [e[2] for e in events if 0.65 < e[0] < 1] == [45, 55, 64]


def test_strum_releases_only_the_inferred_part_of_an_extension():
    events = [(start, 1.6, pitch, 0.7, None) for start in (0, 0.3, 0.6) for pitch in (45, 55, 64)]
    result = drive._release_strums(events, set(), {(0, 45): 0.54, (0, 55): 0.1, (0.3, 64): 1.75})
    assert [n[1] for n in result[:3]] == [0.54, 0.3, 1.6]
    assert result[5][1] == 1.6


def test_strum_rounding_only_changes_the_score_and_respects_sustain():
    notes = [
        Note(id=f"n{i}_{p}", pitch=p, start=i * 0.5 + j * 0.01, end=(i + 1) * 0.5, beat=i, length=1.25)
        for i in range(3)
        for j, p in enumerate((40, 55, 59, 64))
    ]
    notes[0].end = 1.25
    notes[4].beat = 0.75
    media = [(n.start, n.end) for n in notes]
    assert not drive.prepare_strums(notes[:8], STANDARD, 0)
    assert notes[4].beat == 0.75
    costs = drive.prepare_strums(notes, STANDARD, 0)
    assert notes[0].length == 1.25 and notes[1].length == 1 and notes[4].beat == 1
    assert costs[notes[3].id][1] < costs[notes[3].id][2]
    assert [(n.start, n.end) for n in notes] == media
    assert not drive.prepare_strums(notes, STANDARD, 1)


def test_specialist_switch_and_runtime_fallback(tmp_path, monkeypatch):
    path = tmp_path / "audio.wav"
    sf.write(path, audio(), drive.SR)
    general, special = object(), object()
    monkeypatch.setattr(polyphonic, "load", lambda: general)
    load = Mock(return_value=special)
    monkeypatch.setattr(drive, "load", load)
    monkeypatch.setattr(drive, "compressed", lambda samples: True)

    def predict(y, output, times, offset, model):
        if model is special:
            raise polyphonic.PredictionError("bad graph")
        return np.zeros((2, len(times), 54), np.float32)

    monkeypatch.setattr(polyphonic, "predict", predict)

    def infer(enabled):
        return transcribe.analyze(
            path,
            path,
            mode="solo",
            title="test",
            bpm=96,
            meter=4,
            offset=0,
            tuning=STANDARD,
            capo=0,
            attack_model=False,
            string_model=False,
            drive_model=enabled,
            progress=lambda *_: None,
        )

    expected = infer(False)
    load.assert_not_called()
    fallback = infer(True)
    load.assert_called_once()
    assert expected.notes == fallback.notes and any("失真模型运行异常" in w for w in fallback.warnings)


def test_drive_benchmark_only_changes_specialist_and_preserves_audio_timeline(monkeypatch, tmp_path):
    path, target = tmp_path / "in.wav", tmp_path / "hard.wav"
    sf.write(path, audio(), drive.SR)
    benchmark_attacks.hard_clip(path, target)
    assert sf.info(path).frames == sf.info(target).frames
    analyze = Mock(return_value=Score(duration=2))
    monkeypatch.setattr(transcribe, "analyze", analyze)
    for enabled in (False, True):
        benchmark_attacks._predict(target, STANDARD, enabled, drive=True)
        kw = analyze.call_args.kwargs
        assert kw["attack_model"] and kw["polyphonic_model"] and kw["drive_model"] == enabled
