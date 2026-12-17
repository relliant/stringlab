import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import ModuleType
from xml.etree import ElementTree as ET

import guitarpro
import pytest

from backend.app.domain.score import Note, Score
from backend.app.exporters import render

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / ".stringlab/evaluate/round12/exports"
ALPHATAB = ROOT / "frontend/node_modules/@coderline/alphatab/dist/alphaTab.js"


def note(id, beat, length, fret, technique=None, string=1):
    pitches = [64, 59, 55, 50, 45, 40]
    return Note(
        id=id,
        pitch=pitches[string - 1] + fret,
        start=beat * 0.4,
        end=(beat + length) * 0.4,
        beat=beat,
        length=length,
        string=string,
        fret=fret,
        technique=technique,
    )


def score(notes):
    return Score(title="legato", duration=10, bpm=120, notes=notes)


@pytest.fixture
def domain_links(monkeypatch):
    module = ModuleType("backend.app.domain.legato")
    module.links = lambda notes: {}
    monkeypatch.setitem(sys.modules, "backend.app.domain.legato", module)
    return module


def test_chain_cross_bar_and_other_string_split(domain_links):
    a = note("a", 3, 1, 5)
    b = note("b", 4, 1, 7, "hammer")
    c = note("c", 5, 1, 5, "pull")
    other = note("other", 3.5, 1, 2, string=2)
    domain_links.links = lambda notes: {"b": a, "c": b}
    data, warnings = render(score([a, b, c, other]), "gp5")
    song = guitarpro.parse(BytesIO(data))
    notes = [n for m in song.tracks[0].measures for beat in m.voices[0].beats for n in beat.notes]
    assert [(n.value, n.type) for n in notes if n.effect.hammer] == [
        (5, guitarpro.NoteType.tie),
        (7, guitarpro.NoteType.tie),
    ]
    assert not any("击弦或勾弦" in warning for warning in warnings)

    if not ALPHATAB.exists():
        pytest.skip("local alphaTab is not installed")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    path = EXPORTS / "legato-chain.gp5"
    path.write_bytes(data)
    js = """const a = require(process.argv[1]);
const fs = require('fs');
const s = a.importer.ScoreLoader.loadScoreFromBytes(fs.readFileSync(process.argv[2]));
let out = [];
for (const bar of s.tracks[0].staves[0].bars)
 for (const v of bar.voices) for (const b of v.beats) for (const n of b.notes)
  if (n.isHammerPullOrigin) out.push([n.string, n.fret, n.hammerPullDestination?.string, n.hammerPullDestination?.fret]);
console.log(JSON.stringify(out));"""
    result = subprocess.run(
        ["node", "-e", js, str(ALPHATAB), str(path)], check=True, capture_output=True, text=True
    )
    # alphaTab numbers strings in the opposite direction to GP.
    assert json.loads(result.stdout) == [[6, 5, 6, 7], [6, 7, 6, 5]]


def test_conflict_and_quantization_do_not_misdirect(domain_links):
    a = note("a", 0, 1, 5)
    b = note("b", 1.01, 1, 7, "hammer")
    blocker = note("aa", 1.001, 1, 3)
    domain_links.links = lambda notes: {"b": a}
    data, warnings = render(score([a, b, blocker]), "gp5")
    song = guitarpro.parse(BytesIO(data))
    notes = [n for m in song.tracks[0].measures for beat in m.voices[0].beats for n in beat.notes]
    assert not any(n.effect.hammer for n in notes)
    assert any("击弦或勾弦" in w for w in warnings)


def test_musicxml_pairs_and_printable(domain_links):
    a, b, c = note("a", 0, 1, 5), note("b", 1, 1, 7, "hammer"), note("c", 2, 1, 5, "pull")
    domain_links.links = lambda notes: {"b": a, "c": b}
    s = score([a, b, c])
    data, _ = render(s, "musicxml")
    root = ET.fromstring(data)
    for tag in ("hammer-on", "pull-off"):
        assert [x.get("type") for x in root.findall(".//" + tag)] == ["start", "stop"]
    assert len(root.findall(".//slur")) == 4
    text, _ = render(s, "txt")
    assert "H" in text.decode() and "P" in text.decode()
    pdf, _ = render(s, "pdf")
    assert pdf.startswith(b"%PDF-")


def test_real_domain_integration():
    domain = pytest.importorskip("backend.app.domain.legato")
    a, b = note("a", 0, 1, 5), note("b", 1, 1, 7, "hammer")
    assert domain.links([a, b])["b"].id == "a"
    data, _ = render(score([a, b]), "musicxml")
    assert len(ET.fromstring(data).findall(".//hammer-on")) == 2


def test_invalid_mark_is_plain_and_warned(domain_links):
    s = score([note("a", 0, 1, 5), note("b", 2, 1, 7, "hammer")])
    for fmt in ("gp5", "musicxml", "txt", "pdf"):
        data, warnings = render(s, fmt)
        assert any("击弦" in w or "勾弦" in w for w in warnings)
        if fmt == "gp5":
            song = guitarpro.parse(BytesIO(data))
            assert not any(
                n.effect.hammer
                for m in song.tracks[0].measures
                for beat in m.voices[0].beats
                for n in beat.notes
            )
        if fmt == "musicxml":
            assert not ET.fromstring(data).findall(".//hammer-on")
