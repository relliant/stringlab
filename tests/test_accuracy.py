import json

import numpy as np
import pytest

from backend.app.demo import study
from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import transcribe
from backend.benchmark import aggregate, demo_truth, evaluate, guitarset_truth


def analyze(wav):
    return transcribe.analyze(
        wav,
        wav,
        mode="auto",
        tuning=STANDARD,
        capo=0,
        bpm=120,
        offset=0,
        title="Test",
        meter=4,
        progress=lambda *_: None,
    )


def test_arpeggios_ring_across_other_attacks(tmp_path):
    wav = tmp_path / "arpeggio.wav"
    wav.write_bytes(study())
    metrics = evaluate(demo_truth(), analyze(wav))
    assert metrics["false_positives"] <= 5
    assert metrics["false_negatives"] <= 2


@pytest.mark.parametrize("phase_change, expected", [(0, 1), (np.pi, 2)])
def test_equal_volume_repluck_and_decay(phase_change, expected):
    # A slightly detuned A3 rings through an attack on another string. Only
    # the second case contains a new pluck on A3, with unchanged amplitude.
    t = np.arange(22050) / 22050
    wave = np.sin(2 * np.pi * 222 * t + (t >= 0.5) * phase_change) * np.exp(-t)
    wave += (t >= 0.5) * 0.6 * np.sin(2 * np.pi * 329.6 * t)
    events = [(0, 0.5, 57, 0.8, None, 0.9, 0.85), (0.5, 1, 57, 0.72, None, 0.7, 0.8)]
    result = transcribe._refine_attacks(wave, events)
    assert len(result) == expected
    assert result[0][0] == 0 and result[-1][1] == 1


def test_quieter_fast_repeated_notes_survive():
    t = np.arange(22050) / 22050
    wave = np.zeros_like(t)
    candidates = []
    for i in range(5):
        start = 0.2 + i * 0.125
        wave += np.where(
            t >= start, np.exp(-24 * (t - start)) * np.sin(2 * np.pi * 220 * (t - start)), 0
        )
        candidates.append((start, start + 0.125, 57, 0.8 - i * 0.09, None, 0.7, 0.85))
    assert len(transcribe._refine_attacks(wave, candidates)) == 5


def test_octave_artifact_requires_a_stronger_neighbor_and_spectral_evidence():
    t = np.arange(22050) / 22050
    bass = np.sin(2 * np.pi * 110 * t)
    high = np.sin(2 * np.pi * 220 * t)
    candidates = [(0, 0.6, 45, 0.46, None, 0.65, 0.57), (0, 0.6, 57, 0.8, None, 0.9, 0.85)]
    clean = transcribe._refine_attacks(high, candidates)
    assert [event[2] for event in clean] == [57]
    assert len(transcribe._refine_attacks(high + bass, candidates)) == 2
    assert len(transcribe._refine_attacks(high, candidates[:1])) == 1


def test_quantization_does_not_reserve_a_string_past_a_repluck(tmp_path, monkeypatch):
    wav = tmp_path / "repeat.wav"
    wav.write_bytes(study(1))
    events = [(0.065, 0.26, 40, 0.8, None), (0.26, 0.56, 40, 0.8, None)]
    monkeypatch.setattr(transcribe, "_infer", lambda *_: events)
    first, second = analyze(wav).notes
    assert first.end == second.start == 0.26
    assert first.beat + first.length == second.beat
    assert first.string == second.string == 6


def test_guitarset_matching_one_to_one_and_pooled_repeats(tmp_path):
    tracks = [
        {"namespace": "note_midi", "annotation_metadata": {"data_source": str(i)}, "data": []}
        for i in range(6)
    ]
    tracks[0]["data"] = [{"time": t, "duration": 0.05, "value": 40.12} for t in (0.2, 0.28)]
    jams = tmp_path / "performance.jams"
    jams.write_text(json.dumps({"file_metadata": {"duration": 1}, "annotations": tracks}))
    truth = guitarset_truth(jams)
    assert [(n.string, n.fret) for n in truth.notes] == [(6, 0), (6, 0)]
    pred = Score(
        duration=1,
        notes=[
            Note(id="p", pitch=40, start=0.24, end=0.36, beat=0, length=0.25, string=6, fret=0),
        ],
    )
    row = evaluate(truth, pred)
    assert row["hits"] == 1 and row["false_negatives"] == 1 and row["repeated_hits"] == 0
    result = aggregate([row, evaluate(truth, truth)])
    assert result["repeated_recall"] == 0.5
    assert result["precision"] == 1 and result["recall"] == 0.75
    assert result["string_fret_accuracy_when_matched"] == 1
