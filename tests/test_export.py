from io import BytesIO
from xml.etree import ElementTree as ET

import guitarpro
import mido
import pytest

from backend.app.domain.score import Chord, Note, Position, Score
from backend.app.exporters import render


def example():
    return Score(
        title="测试曲",
        duration=10,
        bpm=120,
        meter=4,
        capo=2,
        beats=[0.25, 0.75, 1.35, 1.85, 2.35],
        notes=[
            Note(
                id="edit",
                pitch=66,
                start=1,
                end=3,
                beat=3.5,
                length=1.5,
                string=1,
                fret=0,
                velocity=91,
                locked=True,
                source="manual",
                technique="vibrato",
                candidates=[Position(string=1, fret=0)],
            ),
            Note(id="unassigned", pitch=60, start=3, end=4, beat=6, length=1),
        ],
        chords=[Chord(beat=3.5, name="Am", locked=True)],
    )


def test_json_full_roundtrip_and_no_mutation():
    score = example()
    before = score.model_dump()
    data, warnings = render(score, "json")
    assert Score.model_validate_json(data).model_dump() == before
    assert score.model_dump() == before
    assert warnings == []


def test_midi_tempo_pitch_and_cross_bar_rest():
    data, warnings = render(example(), "mid")
    midi = mido.MidiFile(file=BytesIO(data), charset="utf-8")
    t = 0
    events = []
    for msg in midi.tracks[0]:
        t += msg.time
        events.append((t, msg))
    assert [(t, m.tempo) for t, m in events if m.type == "set_tempo"] == [
        (0, 500000),
        (480, 600000),
        (960, 500000),
    ]
    assert [(t, m.note, m.velocity) for t, m in events if m.type == "note_on"] == [
        (1680, 66, 91),
        (2880, 60, 85),
    ]
    assert (2400, 66) in [(t, m.note) for t, m in events if m.type == "note_off"]
    assert any("未分配" in w for w in warnings)


def test_musicxml_fingering_ties_and_unassigned():
    data, warnings = render(example(), "musicxml")
    root = ET.fromstring(data)
    assert root.findtext(".//capo") == "2"
    notes = root.findall(".//note")
    assert [n.findtext("./notations/technical/fret") for n in notes[:2]] == ["0", "0"]
    assert [n.find("./tie").attrib["type"] for n in notes[:2]] == ["start", "stop"]
    assert root.findtext(".//other-technical") == "vibrato"
    assert root.findtext(".//direction-type/words") == "Am"
    assert any("未分配" in w for w in warnings)


def test_gp5_roundtrip():
    score = example()
    data, warnings = render(score, "gp5")
    song = guitarpro.parse(BytesIO(data))
    track = song.tracks[0]
    assert track.offset == 2
    found = [
        n
        for measure in track.measures
        for voice in measure.voices
        for beat in voice.beats
        for n in beat.notes
    ]
    assert any(n.string == 1 and n.value == 0 for n in found)
    first = track.measures[0].voices[0].beats
    second = track.measures[1].voices[0].beats
    assert first[0].status == guitarpro.BeatStatus.rest
    assert any(n.type == guitarpro.NoteType.tie for b in second for n in b.notes)
    assert any("未分配" in w for w in warnings)


def test_same_string_conflict_warns_without_mutating_score():
    score = Score(
        duration=4,
        notes=[
            Note(id="a", pitch=64, start=0, end=2, beat=0, length=3, string=1, fret=0, locked=True),
            Note(id="b", pitch=65, start=1, end=2, beat=1, length=1, string=1, fret=1, locked=True),
        ],
    )
    before = score.model_dump()
    _, warnings = render(score, "gp5")
    assert any("重叠" in w for w in warnings)
    assert score.model_dump() == before
    data, _ = render(score, "json")
    assert Score.model_validate_json(data).model_dump() == before


def test_pdf_and_text():
    for fmt in ["pdf", "txt"]:
        data, warnings = render(example(), fmt)
        assert data.startswith(b"%PDF-") if fmt == "pdf" else "Am" in data.decode()
        assert any("未分配" in w for w in warnings)
    text, _ = render(example(), "txt")
    assert "测试曲" in text.decode()


def test_invalid_format_and_resource_limits():
    with pytest.raises(ValueError):
        render(example(), "wav")
    score = Score(
        duration=7200,
        bpm=300,
        meter=2,
        notes=[Note(id="far", pitch=60, start=1, end=2, beat=35000, length=1)],
    )
    for fmt in ("gp5", "musicxml", "pdf", "txt"):
        with pytest.raises(ValueError):
            render(score, fmt)


def test_extreme_short_duration_and_invalid_tempo_map():
    score = Score(
        duration=20,
        beats=[0, 17],
        notes=[Note(id="tiny", pitch=60, start=1, end=2, beat=0, length=1e-10)],
    )
    with pytest.raises(ValueError, match="速度范围"):
        render(score, "mid")
    score.beats = []
    data, warnings = render(score, "mid")
    midi = mido.MidiFile(file=BytesIO(data), charset="utf-8")
    assert [m.time for m in midi.tracks[0] if m.type == "note_off"] == [1]
    assert any("量化" in w for w in warnings)
