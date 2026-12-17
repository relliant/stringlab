import pytest

from backend.app.domain.score import STANDARD, Note, Score
from backend.app.pipeline import fretting, video_phrase


def stroke(i, pitch=50):
    start = i * 0.3
    return [
        Note(id=f"{i}_{p}", pitch=p, start=start, end=start + 0.24, beat=i, length=0.75)
        for p in (pitch, pitch + 12)
    ]


def test_octaves_require_two_synchronous_notes_and_favor_repetition():
    notes = stroke(0) + stroke(1, 54) + stroke(8)
    assert fretting._octave_strokes(notes, range(6)) == {1: 1.0, 3: 1.0, 5: 0.35}
    notes[1].start += 0.12
    notes.append(stroke(8, 57)[0])
    assert fretting._octave_strokes(notes, range(7)) == {3: 0.35}
    notes[3].beat += 0.25
    assert not fretting._octave_strokes(notes, range(7))


@pytest.mark.parametrize("string,span", [(6, 2), (5, 2), (4, 3), (3, 3)])
@pytest.mark.parametrize("capo", [0, 3])
def test_repeated_octaves_use_correct_g_b_crossing_with_capo(string, span, capo):
    pitch = STANDARD[string - 1] + capo + 4
    notes = stroke(0, pitch) + stroke(1, pitch)
    # The treble anchor is processed first, even when the decoder emitted bass first.
    for high in notes[1::2]:
        high.string, high.fret, high.source = string - 2, 4 + span, "vision"
        high.visual_evidence = "tip"
    score = Score(duration=2, notes=notes, capo=capo)
    fretting.assign(score)
    assert [(n.string, n.fret) for n in notes] == [(string, 4), (string - 2, 4 + span)] * 2
    assert not score.warnings
    Score.model_validate(score.model_dump())


def test_drop_d_allows_same_fret_octaves_with_a_capo():
    score = Score(duration=2, tuning=[*STANDARD[:-1], 38], capo=2)
    notes = stroke(0, 45) + stroke(1, 45)
    for low, high in (notes[:2], notes[2:]):
        low.string, low.fret = 6, 5
        high.string, high.fret = 3, 0
    score.notes = notes
    preferences = {}
    group = [(n, video_phrase.Sample(n.start, 7, 0)) for n in notes]
    video_phrase._octave_options(score, group, preferences)
    assert all(preferences[n.id][4] < 0 for n in notes[1::2])
    fretting.assign(score, preferences=preferences)
    assert [(n.string, n.fret) for n in notes] == [(6, 5), (4, 5)] * 2
    assert fretting._octave_cost(*notes[:2]) == 0
    Score.model_validate(score.model_dump())


def test_octaves_yield_to_reserved_strings_and_drop_d():
    notes = stroke(0, 42) + stroke(1, 42)
    notes[0].string, notes[0].fret, notes[0].locked = 6, 4, True
    held = stroke(0, 50)[0]
    held.string, held.fret, held.source = 4, 0, "manual"
    held.length, held.end = 1.5, 0.45
    score = Score(duration=2, notes=[held, *notes], tuning=[*STANDARD[:-1], 38])
    fretting.assign(score)
    assert [(n.string, n.fret) for n in score.notes] == [(4, 0), (6, 4), (5, 9), (6, 4), (5, 9)]
    assert not score.warnings
    Score.model_validate(score.model_dump())


def test_repeated_octave_video_requires_support_and_respects_region_and_locks():
    notes = []
    track = []
    for i in range(5):
        low, high = stroke(i)
        low.string, low.fret = 4, 0
        high.string, high.fret = 3, 7
        notes.extend([low, high])
        track.append(video_phrase.Sample(low.start, 5.75, 0))
    notes[-2].locked = True
    score = Score(duration=2, notes=notes)
    before = score.model_copy(deep=True)
    assert not video_phrase.refine(score, track[:1])
    assert not video_phrase.refine(score, track, section=(0, 0.5))
    assert score == before
    assert video_phrase.refine(score, track, section=(0.25, 1.5)) == 3
    for i in (2, 4, 6):
        assert (notes[i].string, notes[i].fret, notes[i].visual_evidence) == (5, 5, "range")
    for i in (0, 1, 3, 5, 7, 8, 9):
        assert notes[i] == before.notes[i]
    Score.model_validate(score.model_dump())
