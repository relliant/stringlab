from io import BytesIO
from xml.etree import ElementTree as ET

import guitarpro
import mido
import pytest
from pydantic import ValidationError

from backend.app.domain.score import Note, Score
from backend.app.exporters import render


def muted_score():
    notes = [
        Note(
            id=f"dead{i}",
            pitch=pitch + 2,
            start=0,
            end=3,
            beat=3.5,
            length=2,
            string=i,
            fret=0,
            technique="dead",
        )
        for i, pitch in enumerate([64, 59, 55, 50, 45, 40], 1)
    ]
    notes.append(
        Note(
            id="pm", pitch=68, start=3, end=4, beat=6, length=1, string=1, fret=2, technique="palm_mute"
        )
    )
    return Score(title="Muted", duration=8, bpm=120, capo=2, notes=notes)


def test_dead_requires_position_and_open_bookkeeping_pitch():
    base = {"id": "a", "pitch": 66, "start": 0, "end": 1, "beat": 0, "length": 1, "technique": "dead"}
    with pytest.raises(ValidationError):
        Note(**base)
    with pytest.raises(ValidationError):
        Note(**base, string=1, fret=1)
    with pytest.raises(ValidationError):
        Score(duration=2, capo=2, notes=[Note(**{**base, "pitch": 64}, string=1, fret=0)])
    score = muted_score()
    assert Score.model_validate_json(score.model_dump_json()) == score


def test_gp5_dead_attacks_and_palm_mute_roundtrip():
    score = muted_score()
    data, warnings = render(score, "gp5")
    song = guitarpro.parse(BytesIO(data))
    notes = [
        n for measure in song.tracks[0].measures for beat in measure.voices[0].beats for n in beat.notes
    ]
    dead = [n for n in notes if n.type == guitarpro.NoteType.dead]
    assert sorted(n.string for n in dead) == list(range(1, 7))
    assert all(n.value == 0 for n in dead)
    assert not any(n.type == guitarpro.NoteType.tie for n in notes)
    pitched = [n for n in notes if n.type == guitarpro.NoteType.normal]
    assert len(pitched) == 1 and pitched[0].value == 2 and pitched[0].effect.palmMute
    assert any("闷音" in warning for warning in warnings)


def test_gp5_split_dead_does_not_repeat_when_other_string_attacks():
    score = Score(
        duration=4,
        notes=[
            Note(
                id="dead",
                pitch=64,
                start=0,
                end=2,
                beat=0,
                length=3,
                string=1,
                fret=0,
                technique="dead",
            ),
            Note(id="pitched", pitch=59, start=1, end=2, beat=1, length=1, string=2, fret=0),
        ],
    )
    data, _ = render(score, "gp5")
    song = guitarpro.parse(BytesIO(data))
    notes = [n for m in song.tracks[0].measures for b in m.voices[0].beats for n in b.notes]
    assert [(n.string, n.type) for n in notes if n.string == 1] == [(1, guitarpro.NoteType.dead)]
    assert any(n.string == 2 and n.type == guitarpro.NoteType.normal for n in notes)


def test_midi_omits_dead_preserves_palm_mute_pitch():
    data, warnings = render(muted_score(), "mid")
    midi = mido.MidiFile(file=BytesIO(data))
    assert [(m.note, m.velocity) for track in midi.tracks for m in track if m.type == "note_on"] == [
        (68, 85)
    ]
    assert any("省略 6" in warning for warning in warnings)


def test_print_and_musicxml_distinguish_muting():
    score = muted_score()
    text, warnings = render(score, "txt")
    assert "x---" in text.decode()
    assert "2(PM)" in text.decode()
    assert not any("技巧未显示" in warning for warning in warnings)
    pdf, _ = render(score, "pdf")
    assert pdf.startswith(b"%PDF-")
    xml, warnings = render(score, "musicxml")
    root = ET.fromstring(xml)
    dead = [n for n in root.findall(".//note") if n.find("unpitched") is not None]
    assert len(dead) == 6
    assert {n.findtext("notations/technical/string") for n in dead} == set("123456")
    assert all(n.findtext("notehead") == "x" and n.find("tie") is None for n in dead)
    assert root.findtext(".//other-technical") == "P.M."
    assert any("无音高" in warning for warning in warnings)
