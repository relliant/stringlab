import pytest

from backend.app.domain.score import Note, Score
from backend.app.pipeline.vision import _apply_observations


def run():
    score = Score(duration=5)
    obs = {}
    # Same position for more than the 600 ms local context window.
    for i, pitch in enumerate((66, 64, 63, 61, 59, 58, 56)):
        t = i * 0.26
        score.notes.append(
            Note(
                id=f"n{i}",
                start=t,
                end=t + 0.2,
                beat=i,
                length=0.5,
                pitch=pitch,
                string=2 if pitch >= 59 else 3,
                fret=pitch - (59 if pitch >= 59 else 55),
            )
        )
        obs[i] = [(set(), (7, 12))] * 3
    obs[0] = [({(3, 11)}, (7, 12))] * 3
    obs[1] = [({(3, 9)}, (7, 12))] * 3
    return score, obs


def test_entire_phrase_supplies_position_without_mutating_pitch_or_timing():
    s, obs = run()
    before = [(n.pitch, n.start, n.end, n.beat, n.length) for n in s.notes]
    assert _apply_observations(s, obs) >= 3
    assert (s.notes[-1].string, s.notes[-1].fret, s.notes[-1].visual_evidence) == (5, 11, "phrase")
    assert before == [(n.pitch, n.start, n.end, n.beat, n.length) for n in s.notes]
    assert Score.model_validate_json(s.model_dump_json()) == s


@pytest.mark.parametrize(
    "case", ["lock", "manual", "excluded", "long_gap", "jump", "conflict", "no_anchor", "ambiguous"]
)
def test_path_does_not_override_protected_or_unsupported_notes(case):
    s, obs = run()
    last = s.notes[-1]
    if case == "lock":
        last.locked = True
    if case == "manual":
        last.source = "manual"
    if case == "excluded":
        del obs[6]
    if case == "long_gap":
        last.start, last.end = 3, 3.2
    if case == "jump":
        obs[6] = [(set(), (1, 4))] * 3
    if case == "conflict":
        s.notes.append(
            Note(
                id="reserved",
                pitch=57,
                string=5,
                fret=12,
                start=1.5,
                end=2,
                beat=6.25,
                length=0.5,
                locked=True,
            )
        )
    if case == "no_anchor":
        obs[0] = obs[1] = [(set(), (7, 12))] * 3
    if case == "ambiguous":
        obs[6] = [({(5, 11)}, (7, 12)), ({(4, 6)}, (7, 12))]
    before = last.model_copy(deep=True)
    _apply_observations(s, obs)
    assert last == before


def test_shared_attack_keeps_non_first_fingertip_without_counting_extra_frames():
    from backend.app.pipeline.hand_path import _segments

    score, obs = run()
    score.notes[1].start = 0.01
    score.notes[1].beat = 0
    score.notes[2].start = 0.48  # Keep the following attack within the same phrase.
    obs[0] = [(set(), (7, 12))] * 3
    groups = {0: {1: (3, 9, "tip")}}
    segment = next(_segments(score, obs, groups))
    assert segment[0][1] == [0, 1] and segment[0][3] == [9]
    assert len(segment) == len(score.notes) - 1


def test_strong_open_string_and_single_chord_are_not_a_phrase():
    score, obs = run()
    n = score.notes[4]
    n.string, n.fret = 2, 0
    n.string_scores = [0, 0.95, 0.05, 0, 0, 0]
    _apply_observations(score, obs)
    assert n.fret == 0 and n.visual_evidence is None
    score, obs = run()
    for n in score.notes:
        n.start = 0.01
    _apply_observations(score, obs)
    assert not any(n.visual_evidence == "phrase" for n in score.notes)
