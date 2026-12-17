import json
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import guitarpro
import pytest

from backend.app.domain.score import STANDARD, Note, Score
from backend.app.exporters import render

ALPHATAB = (
    Path(__file__).resolve().parents[1] / "frontend/node_modules/@coderline/alphatab/dist/alphaTab.js"
)


def note(id, beat, fret, technique=None, *, length=1, string=1, **kwargs):
    return Note(
        id=id,
        beat=beat,
        length=length,
        start=beat / 2,
        end=(beat + length) / 2,
        pitch=STANDARD[string - 1] + fret,
        string=string,
        fret=fret,
        technique=technique,
        **kwargs,
    )


def phrase():
    return Score(
        title="Slides",
        bpm=120,
        duration=6,
        notes=[
            note("a", 3, 5, "slide", slide_to="b", length=2),
            note("other", 3.5, 4, string=2),
            note("c", 6, 3, "vibrato"),
            note("b", 5, 7, "slide", slide_to="c"),
            note("bend", 7, 9, "bend", bend_semitones=1.5, length=2),
            note("pm", 9, 8, "palm_mute"),
        ],
    )


def gp_notes(data):
    song = guitarpro.parse(BytesIO(data))
    return [n for m in song.tracks[0].measures for b in m.voices[0].beats for n in b.notes]


def test_gp5_slides_on_last_segments_and_bend_on_attack_only():
    score = phrase()
    before = score.model_dump()
    data, warnings = render(score, "gp5")
    assert score.model_dump() == before
    assert not any("滑音" in w or "推弦" in w for w in warnings)
    notes = [n for n in gp_notes(data) if n.string == 1]
    assert [
        (n.value, n.type, n.effect.slides, notes[i + 1].value)
        for i, n in enumerate(notes)
        if n.effect.slides
    ] == [
        (5, guitarpro.NoteType.tie, [guitarpro.SlideType.shiftSlideTo], 7),
        (7, guitarpro.NoteType.normal, [guitarpro.SlideType.shiftSlideTo], 3),
    ]
    assert not any(n.effect.hammer for n in notes)
    assert [(n.value, n.type) for n in notes if n.effect.bend] == [(9, guitarpro.NoteType.normal)]
    assert any(n.effect.vibrato and n.value == 3 for n in notes)
    assert any(n.effect.palmMute and n.value == 8 for n in notes)


def test_explicit_bend_range_in_gp5_and_musicxml():
    amounts = [i / 2 for i in range(1, 9)]
    score = Score(
        duration=5,
        notes=[note(str(i), i, 7, "bend", bend_semitones=a) for i, a in enumerate(amounts)],
    )
    data, _ = render(score, "gp5")
    bends = [n.effect.bend for n in gp_notes(data)]
    assert all(b.type == guitarpro.BendType.bend and b.points[0].value == 0 for b in bends)
    assert [b.value / 50 for b in bends] == amounts
    assert [b.points[-1].value / 2 for b in bends] == amounts
    xml, _ = render(score, "musicxml")
    assert [
        float(x.text) for x in ET.fromstring(xml).findall(".//technical/bend/bend-alter")
    ] == amounts


def test_musicxml_concurrent_links_are_paired_in_order_per_string():
    score = Score(
        duration=3,
        notes=[
            note("short", 0, 4, string=3, length=0.5),
            note("a", 0, 5, "slide", slide_to="b"),
            note("d", 0, 8, "slide", string=2, slide_to="e"),
            note("b", 1, 7, "slide", slide_to="c"),
            note("e", 1, 6, string=2),
            note("c", 2, 3),
        ],
    )
    xml, _ = render(score, "musicxml")
    root = ET.fromstring(xml)
    pairs = {}
    for n in root.findall(".//note"):
        for slide in n.findall("notations/slide"):
            tech = n.find("notations/technical")
            pairs.setdefault(slide.get("number"), []).append(
                (tech.findtext("string"), tech.findtext("fret"), slide.get("type"))
            )
    assert sorted(pairs.values()) == [
        [("1", "5", "start"), ("1", "7", "stop"), ("1", "7", "start"), ("1", "3", "stop")],
        [("2", "8", "start"), ("2", "6", "stop")],
    ]
    assert not root.findall(".//slur")


@pytest.mark.parametrize("fmt", ["gp5", "musicxml"])
def test_alphatab_roundtrip(fmt):
    if not ALPHATAB.exists() or not shutil.which("node"):
        pytest.skip("local alphaTab and Node are required")
    data, _ = render(phrase(), fmt)
    js = """const a = require(process.argv[1]);
const score = a.importer.ScoreLoader.loadScoreFromBytes(require('fs').readFileSync(0));
const out = [];
for (const bar of score.tracks[0].staves[0].bars)
 for (const v of bar.voices) for (const b of v.beats) for (const n of b.notes) {
   if (n.slideOutType) out.push(['slide', n.slideOutType, n.string, n.fret, n.slideTarget?.string, n.slideTarget?.fret]);
   if (n.hasBend) out.push(['bend', n.fret, n.bendPoints.at(-1).value / 2]);
   if (n.vibrato) out.push(['vibrato', n.fret]);
   if (n.isPalmMute) out.push(['palm', n.fret]);
 }
console.log(JSON.stringify(out));"""
    result = subprocess.check_output(["node", "-e", js, str(ALPHATAB)], input=data)
    assert json.loads(result) == [
        ["slide", 1, 6, 5, 6, 7],
        ["slide", 1, 6, 7, 6, 3],
        ["vibrato", 3],
        ["bend", 9, 1.5],
        ["palm", 8],
    ]


@pytest.mark.parametrize("fmt", ["gp5", "musicxml", "txt", "pdf"])
def test_missing_target_or_amount_is_plain_and_warned(fmt):
    score = Score(duration=3, notes=[note("a", 0, 5, "slide"), note("b", 1, 7, "bend")])
    data, warnings = render(score, fmt)
    assert any("滑音" in w for w in warnings) and any("推弦" in w for w in warnings)
    if fmt == "gp5":
        assert not any(n.effect.slides or n.effect.bend for n in gp_notes(data))
    elif fmt == "musicxml":
        root = ET.fromstring(data)
        for tag in ("slide", "bend", "other-technical"):
            assert root.find(f".//{tag}") is None
    elif fmt == "txt":
        assert "5/" not in data.decode() and "7b" not in data.decode()


def test_stale_slide_id_cannot_retarget_a_replacement_note():
    score = Score(duration=2, notes=[note("a", 0, 5, "slide", slide_to="b"), note("b", 1, 7)])
    # A caller can modify the score in memory after it passed validation.
    score.notes[1] = note("replacement", 1, 7)
    gp, warnings = render(score, "gp5")
    assert any("滑音" in w for w in warnings)
    assert not any(n.effect.slides for n in gp_notes(gp))
    xml, _ = render(score, "musicxml")
    assert not ET.fromstring(xml).findall(".//slide")
    text, _ = render(score, "txt")
    assert "5/" not in text.decode()


def test_only_the_coarser_grid_loses_a_short_slide():
    score = Score(
        duration=2,
        notes=[note("a", 0, 5, "slide", slide_to="b", length=0.02), note("b", 0.02, 7)],
    )
    gp, warnings = render(score, "gp5")
    assert not any(n.effect.slides for n in gp_notes(gp))
    assert any("滑音" in w for w in warnings)
    xml, warnings = render(score, "musicxml")
    assert not any("滑音" in w for w in warnings)
    assert [s.get("type") for s in ET.fromstring(xml).findall(".//slide")] == ["start", "stop"]


@pytest.mark.parametrize("fmt", ["gp5", "musicxml"])
@pytest.mark.parametrize("collision", ["collapsed", "displaced", "gap"])
def test_quantization_cannot_redirect_a_slide(fmt, collision):
    end = target = 1
    notes = []
    if collision == "collapsed":
        end = target = 0.0005
    elif collision == "displaced":
        # A later attack wins the GP5 tick by ID. MusicXML keeps both voices.
        notes.append(note("aaa", 1.0005, 4))
    else:
        # Within the domain's timing tolerance but on opposite sides of a grid boundary.
        boundary = 0.5 / (16 if fmt == "gp5" else 480)
        end, target = 1 + boundary - 0.0002, 1 + boundary + 0.0002
    notes += [note("source", 0, 5, "slide", length=end, slide_to="target"), note("target", target, 7)]
    score = Score(duration=3, notes=notes)
    data, warnings = render(score, fmt)
    assert any("滑音" in w and "量化" in w for w in warnings)
    if fmt == "gp5":
        assert not any(n.effect.slides for n in gp_notes(data))
    else:
        assert not ET.fromstring(data).findall(".//slide")


@pytest.mark.parametrize("fmt", ["txt", "pdf"])
def test_readable_tab_marks(fmt):
    data, warnings = render(phrase(), fmt)
    assert not any("技巧未显示" in w for w in warnings)
    if fmt == "pdf":
        assert data.startswith(b"%PDF-")
        if not shutil.which("pdftotext"):
            pytest.skip("pdftotext is required for inspecting the PDF")
        data = subprocess.check_output(["pdftotext", "-layout", "-", "-"], input=data)
    text = data.decode()
    assert all(mark in text for mark in ("5/", "7\\", "3~", "9b+1.5", "8(PM)"))
