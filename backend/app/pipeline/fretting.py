"""Infer playable guitar positions while keeping manually locked notes intact.

The search is a bounded dynamic program: each state tracks sounding strings and
hand position. It favors assigning more notes before minimizing playing cost.
"""

from bisect import bisect_left
from dataclasses import dataclass
from math import log

from ..domain.score import Position, Score

_BEAM_WIDTH = 128


@dataclass(slots=True)
class _Path:
    previous: "_Path | None"
    index: int
    position: Position | None


@dataclass(slots=True)
class _State:
    # Entries are (end time, string, fret); locked conflicts can share a string.
    active: tuple[tuple[float, int, int], ...]
    hand: int
    missing: int
    cost: float
    path: _Path | None


def _octave_strokes(notes, order):
    """Mark simultaneous octave pairs, excluding arpeggios and full chords."""
    pairs = {}
    for i in range(1, len(order)):
        a, b = notes[order[i - 1]], notes[order[i]]
        if a.beat != b.beat or abs(a.start - b.start) > 0.095 or abs(a.pitch - b.pitch) != 12:
            continue
        if (i >= 2 and notes[order[i - 2]].beat == a.beat) or (
            i + 1 < len(order) and notes[order[i + 1]].beat == a.beat
        ):
            continue
        pairs[i] = a.start
    times = list(pairs.values())
    return {
        i: 1.0 if any(0.065 <= abs(t - s) <= 1.5 for s in times[max(0, j - 2) : j + 3]) else 0.35
        for j, (i, t) in enumerate(pairs.items())
    }


def _octave_cost(low, high):
    # Fretted octaves usually skip one string. Compute the actual reach from
    # legal positions so the G/B crossing, capo and altered tunings still work.
    gap = low.string - high.string
    span = high.fret - low.fret
    if not low.fret or not high.fret:
        return 0.45 * max(0, abs(span) - 3) + 0.8 * abs(gap - 2)
    # In Drop D the sixth and fourth strings form an octave at the same fret.
    if gap == 2 and 0 <= span <= 4:
        return 0.0
    return 1.6 + 0.6 * abs(gap - 2) + 0.45 * max(0, abs(span) - 3)


def assign(
    score: Score,
    *,
    preferences: dict[str, dict[int, float]] | None = None,
    timbre_weight: float = 0.6,
    allowed_strings: dict[str, set[int]] | None = None,
) -> None:
    """Assign inferred positions and legal candidates to *score* in place.

    Locked notes are left unchanged. Unassignable notes remain in the score
    with no string/fret; a warning records the number requiring review. Time
    intervals are half-open, so a string becomes available exactly when its
    previous note ends.
    """
    # Conflicts must be solved on the same (quantized) timeline as the editor/exporters.
    result = score
    fixed = [n.technique == "dead" or n.locked or n.source in ("manual", "vision") for n in score.notes]
    # Reserve anchors first, then build the voicing bass to treble, independently
    # of the order the decoder happened to emit simultaneous peaks in.
    order = sorted(
        (i for i, n in enumerate(result.notes) if n.technique != "dead"),
        key=lambda i: (result.notes[i].beat, not fixed[i], result.notes[i].pitch, i),
    )
    distances = [2 ** (-(score.capo + f) / 12) for f in range(25)]
    states = [_State((), 0, 0, 0.0, None)]

    # Reserve locked notes in advance, including those that start later than an
    # inferred sustained note. Prefix maxima permit interval queries in log time.
    reservations: dict[int, list[tuple[float, float]]] = {s: [] for s in range(1, 7)}
    for note, protected in zip(result.notes, fixed):
        if note.technique == "dead":
            note.candidates = []
        if protected and note.string is not None:
            reservations[note.string].append((note.beat, note.beat + note.length))
    intervals: dict[int, tuple[list[float], list[float]]] = {}
    locked_conflict = False
    for string, entries in reservations.items():
        starts: list[float] = []
        max_ends: list[float] = []
        for start, end in sorted(entries):
            if max_ends and max_ends[-1] > start:
                locked_conflict = True
            starts.append(start)
            max_ends.append(max(end, max_ends[-1] if max_ends else end))
        intervals[string] = (starts, max_ends)

    octaves = _octave_strokes(result.notes, order)
    opens = {pitch + score.capo for pitch in score.tuning}
    previous = None
    for ordinal, index in enumerate(order):
        note = result.notes[index]
        gap = max(0, note.start - previous.start) if previous else 0
        simultaneous = previous is not None and previous.beat == note.beat
        reset = previous is not None and note.start - previous.end > 0.9 and not simultaneous
        speed = 1.0 if simultaneous else max(0.44, 1.12 - 1.4 * gap)
        open_bias = 0.0
        if note.pitch in opens:
            nearby = [
                score.notes[i].pitch
                for i in order[max(0, ordinal - 8) : ordinal + 9]
                if abs(score.notes[i].start - note.start) < 3
            ]
            ringing = [p for p in nearby if p in opens]
            if len(set(ringing)) >= 3 and len(ringing) >= 0.5 * len(nearby):
                open_bias = 0.8
        interval = (note.pitch - previous.pitch) if previous else 0
        if not fixed[index]:
            note.candidates = result.positions(note.pitch)
            allowed = allowed_strings.get(note.id) if allowed_strings else None
            choices: list[Position | None] = [
                p for p in note.candidates if allowed is None or p.string in allowed
            ]
            choices.append(None)
        else:
            choices = [
                Position(string=note.string, fret=note.fret) if note.string is not None else None
            ]

        # Soft evidence cannot bypass reservations or sacrifice an assignable note.
        penalties = dict(preferences.get(note.id, {})) if preferences else {}
        if note.string_scores and not fixed[index]:
            for string, probability in enumerate(note.string_scores, 1):
                penalties[string] = penalties.get(string, 0) - timbre_weight * log(0.15 + probability)
        next_states: dict[tuple[tuple[tuple[float, int, int], ...], int], _State] = {}
        for state in states:
            active = tuple(item for item in state.active if item[0] > note.beat)
            occupied = {item[1] for item in active}
            for position in choices:
                if position is not None and not fixed[index]:
                    starts, max_ends = intervals[position.string]
                    last = bisect_left(starts, note.beat + note.length) - 1
                    if position.string in occupied or (last >= 0 and max_ends[last] > note.beat):
                        continue
                new_active = active
                hand = 0 if reset and not active else state.hand
                cost = state.cost
                missing = state.missing
                if position is None:
                    # A locked note with no position cannot reserve a string.
                    missing += 1
                else:
                    cost += penalties.get(position.string, 0)
                    new_active = tuple(
                        sorted((*active, (note.beat + note.length, position.string, position.fret)))
                    )
                    frets = [fret for _, _, fret in new_active if fret > 0]
                    prior = state.path.position if state.path else None
                    if prior and ordinal in octaves:
                        low, high = (prior, position) if interval > 0 else (position, prior)
                        cost += octaves[ordinal] * _octave_cost(low, high)
                    if prior and not simultaneous and gap < 0.48 and position.string != prior.string:
                        # Same-note re-plucks and close melodic steps rarely
                        # skip strings, even when the previous note has ended.
                        skipped = abs(position.string - prior.string) - 1
                        if not interval:
                            cost += 1.3
                        elif abs(interval) <= 4:
                            cost += 0.16 + 0.5 * skipped
                    if position.fret:
                        # Track a comfortable three-fret reach. Wider stretches
                        # are possible, but cost more than changing fingers.
                        new_hand = max(1, position.fret - 2, min(hand, position.fret))
                        cost += abs(new_hand - hand) * speed if hand else position.fret * 0.09
                        hand = new_hand
                    elif hand <= 3:
                        cost -= open_bias
                    else:
                        # Open strings are common in the first five frets. Higher
                        # up the neck, favor staying in position for timbre.
                        cost += 0.26 * min(hand - 3, 5)
                    if len(frets) > 1:
                        lo, hi = min(frets), max(frets)
                        # Fractional scale length makes a stretch above the
                        # octave less expensive than the same one near the nut.
                        reach = distances[lo] - distances[hi]
                        cost += max(0, hi - lo - 3) ** 2 * 0.7 + 450 * max(0, reach - 0.145) ** 2
                    cost += position.fret * 0.006 + max(0, position.fret - 12) * 0.09
                path = _Path(state.path, index, position)
                candidate = _State(new_active, hand, missing, cost, path)
                key = (new_active, hand)
                current = next_states.get(key)
                if current is None or (missing, cost) < (current.missing, current.cost):
                    next_states[key] = candidate
        previous = note
        states = sorted(next_states.values(), key=lambda s: (s.missing, s.cost))[:_BEAM_WIDTH]

    if not order:
        return
    best = min(states, key=lambda s: (s.missing, s.cost))
    path = best.path
    missing = 0
    while path is not None:
        note = result.notes[path.index]
        if not fixed[path.index]:
            note.string = path.position.string if path.position else None
            note.fret = path.position.fret if path.position else None
        if path.position is None:
            missing += 1
        path = path.previous

    warnings = []
    if missing:
        warnings.append(f"{missing} 个音符无法分配弦品，请人工校对。")
    if locked_conflict:
        warnings.append("锁定音符与同时发声的音符存在同弦冲突，请人工校对。")
    for warning in warnings:
        if warning not in result.warnings and len(result.warnings) < 100:
            result.warnings.append(warning)
