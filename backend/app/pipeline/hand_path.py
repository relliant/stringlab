"""Infer a moving left-hand position from independent attacks within a phrase."""

import numpy as np


def smooth_centers(samples):
    # Half-fret states represent the centre of a typical four-fret reach.
    states = np.arange(1, 24.5, 0.5)
    movement = np.abs(states[:, None] - states[None, :])
    cost = np.zeros(len(states))
    trace = []
    for center, tips in samples:
        transition = cost[:, None] + np.minimum(movement * 0.95, 3.5)
        trace.append(transition.argmin(axis=0))
        cost = transition.min(axis=0) + np.abs(states - center)
        for fret in tips:
            cost += np.maximum(0, abs(states - fret) - 2) * 1.5
    k = int(cost.argmin())
    path = []
    for predecessor in reversed(trace):
        path.append(states[k])
        k = predecessor[k]
    return path[::-1]


def _segments(score, observations, proposals):
    segment = []
    for i in sorted(observations, key=lambda j: score.notes[j].start):
        n = score.notes[i]
        if n.technique == "dead" or n.locked or n.source != "audio":
            continue
        bounds = [b for _, b in observations[i] if b]
        if len(bounds) < 2:
            continue
        centers = [(a + b) / 2 for a, b in bounds]
        if max(centers) - min(centers) > 2:
            continue
        center = float(np.median(centers))
        tip = proposals.get(n.beat, {}).get(i)
        fret = tip[1] if tip and tip[2] == "tip" else None
        if segment:
            t, indices, last, tips = segment[-1]
            if n.start - t < 0.065:
                # Use each distinct fingertip even if the chord's first note
                # has no direct match. Shared frames still count as one attack.
                indices.append(i)
                if fret is not None and fret not in tips:
                    tips.append(fret)
                continue
            if (
                n.start - t > 0.5
                or abs(center - last) > 3
                or n.start - segment[0][0] > score.meter * 120 / score.bpm
            ):
                yield segment
                segment = []
        segment.append((n.start, [i], center, [fret] if fret is not None else []))
    if segment:
        yield segment


def phrase_positions(score, observations, proposals, held=None):
    """Only infer inside runs with repeated, independent visual corroboration."""
    held = held or {}
    result = {}
    for segment in _segments(score, observations, proposals):
        if len(segment) < 4:
            continue
        anchors = set()
        corroborated = set()
        pitches = set()
        for t, indices, center, _ in segment:
            for i in indices:
                n = score.notes[i]
                direct = proposals.get(n.beat, {}).get(i)
                if direct and direct[2] == "tip" and abs(direct[1] - center) <= 3:
                    anchors.add(t)
                legal = {(p.string, p.fret) for p in score.positions(n.pitch)}
                touches = set().union(*(positions & legal for positions, _ in observations[i]))
                if len(touches) == 1 and abs(next(iter(touches))[1] - center) <= 3:
                    corroborated.add(t)
                    pitches.add(n.pitch)
        if len(pitches) < 2 or len(corroborated) < (2 if anchors else 3):
            continue
        path = smooth_centers((center, tips) for _, _, center, tips in segment)
        for (_, indices, _, _), center in zip(segment, path):
            for i in indices:
                n = score.notes[i]
                if i in proposals.get(n.beat, {}):
                    continue
                frames = observations[i]
                bounds = [b for _, b in frames if b]
                if not bounds:
                    continue
                positions = score.positions(n.pitch)
                legal = {(p.string, p.fret) for p in positions}
                touches = set().union(*(pts & legal for pts, _ in frames))
                if len(touches) > 1:
                    continue
                scores = n.string_scores
                if n.fret == 0 and (
                    center < 6 or (scores and scores[n.string - 1] >= 0.75) or not anchors
                ):
                    continue
                choices = []
                for p in positions:
                    if not p.fret or abs(p.fret - center) > 2.75:
                        continue
                    if not any(lo <= p.fret <= hi for lo, hi in bounds):
                        continue
                    cost = abs(p.fret - center)
                    if scores:
                        cost -= 0.45 * scores[p.string - 1]
                    if (p.string, p.fret) in touches:
                        cost -= 1.5
                    elif len(held.get(i, ())) == 1 and (p.string, p.fret) in held[i]:
                        # Stable proximity to a wire can resolve a tie inside a
                        # verified phrase. Never use it as a fingertip anchor.
                        cost -= 1.0
                    choices.append((float(cost), p.string, p.fret))
                choices.sort()
                if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 0.65):
                    continue
                _, string, fret = choices[0]
                if touches and (string, fret) not in touches:
                    continue
                if string == n.string:
                    continue
                result[i] = (string, fret, "phrase")
    return result
