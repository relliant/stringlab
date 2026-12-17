import numpy as np
import pytest

from backend.app.pipeline import lead_recovery as recovery


def tone(t, pitch=57, end=None):
    return (t, end if end is not None else t + 0.1, pitch, 0.72, None)


def signal(partials=range(1, 7)):
    t = np.arange(2 * 22050) / 22050 - 1
    return 0.05 * (t >= 0) * sum(np.sin(2 * np.pi * 220 * h * t) for h in partials)


def review(events, proposals, *, share=0.8, width=0.15, playable=None, partials=range(1, 7)):
    bus = signal(partials)
    return recovery.recover(
        events,
        proposals,
        bus,
        width * bus,
        share * bus,
        range(40, 89) if playable is None else playable,
        0,
        120,
    )


def test_replucked_lead_requires_context_and_preserves_attacks():
    anchors = [tone(0.75, end=1.21), tone(1.25)]
    candidates = [*anchors, tone(1, end=1.4), tone(1.02)]
    result, n = review(anchors, candidates)
    assert n == 1
    assert [row[0] for row in result] == [0.75, 1, 1.25]
    assert result[0][1] == 1 and result[1][1] == 1.25
    assert result[1][3] <= 0.6 and anchors[0][1] == 1.21
    assert review(result, candidates) == (result, 0)
    assert review([anchors[0]], candidates)[1] == 0


def test_octave_has_independent_odd_harmonics():
    anchors = [tone(0.5), tone(1, 69)]
    proposals = anchors + [tone(1)]
    assert review(anchors, proposals)[1] == 1
    assert review(anchors, proposals, partials=[2, 4, 6])[1] == 0
    assert review(anchors, proposals, partials=[1])[1] == 0
    assert review(anchors, proposals, playable=[69])[1] == 0
    assert review([tone(1, 69)], proposals)[1] == 0


def test_power_chord_requires_repeated_strokes_and_a_surviving_fifth():
    notes = [tone(0.25), tone(0.5), tone(0.75), tone(1), tone(1, 64)]
    lead = [tone(0.25), tone(1, 64)]
    assert review(lead, notes, share=0.36, width=0.4)[1] == 1
    assert review(lead, notes[1:], share=0.36, width=0.4)[1] == 0
    assert review(lead[:1], notes, share=0.36, width=0.4)[1] == 0


@pytest.mark.parametrize(("share", "width"), [(0.1, 0.2), (0.8, 0.8), (0.55, 0), (0, 0)])
def test_weak_or_wide_overdub_cannot_trigger_a_recovery(share, width):
    lead = [tone(0.75), tone(1.25)]
    assert review(lead, [*lead, tone(1)], share=share, width=width) == (lead, 0)


def test_distinguish_close_detector_disagreement_from_fast_run():
    lead = [tone(0.91), tone(1.25)]
    proposed = [*lead, tone(1)]
    assert review(lead, proposed)[1] == 0
    assert review([tone(0.75), *lead], proposed)[1] == 1
    assert review([tone(0.75), tone(0.95), *lead], proposed)[1] == 0


def test_two_dry_plucks_with_harmonics_do_not_create_a_second_octave():
    # Two isolated A3 plucks have upper harmonics but no A4 voice.
    t = np.arange(2 * 22050) / 22050
    bus = sum(
        0.05
        * ((t >= start) & (t < start + 0.18))
        * sum(np.sin(2 * np.pi * 220 * h * (t - start)) for h in range(1, 7))
        for start in (0.75, 1)
    )
    events = [tone(0.75), tone(1)]
    combined = events + [tone(0.75, 69), tone(1, 69)]
    result, added = recovery.recover(events, combined, bus, bus * 0, bus, range(40, 89), 0, 120)
    assert added == 0
    assert result == events


def test_sustain_without_a_new_attack_is_preserved():
    steady = np.tile(signal()[22050:], 2)
    lead = [tone(0.75, end=1.2), tone(1.25)]
    assert recovery.recover(lead, lead + [tone(1)], steady, steady * 0, steady, {57}, 0, 120) == (
        lead,
        0,
    )
    assert recovery._support(steady, steady, steady, 1.98, 57) is None
    assert recovery._support(steady, steady, steady, 1, 120) is None
