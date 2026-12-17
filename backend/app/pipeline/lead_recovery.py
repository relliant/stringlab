"""Review attacks heard in the combined guitar but missing from the lead."""

from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np

from .attacks import clip_repeats


def _support(bus, side, lead, start, pitch):
    # One bin per harmonic, chosen on the bus. Comparing different peaks in
    # the two signals would count a nearby string as evidence for this one.
    i = round((start + 0.004) * 22050)
    width = 2048
    if i < 0 or i + width > min(len(bus), len(lead)):
        return None
    f = 440 * 2 ** ((pitch - 69) / 12)
    bins = np.rint(f * np.arange(1, 7) * 4096 / 22050).astype(int)
    if bins[0] < 2 or bins[-1] + 2 >= 2049:
        return None
    window = np.stack([x[i : i + width] for x in (bus, side, lead)]) * np.hanning(width)
    spectrum = np.abs(np.fft.rfft(window, 4096))
    peaks = bins + spectrum[0, bins[:, None] + np.arange(-2, 3)].argmax(1) - 2
    full, spread, main = spectrum[:, peaks]
    if full.max() < 0.01 or np.count_nonzero(full >= 0.15 * full.max()) < 3:
        return None
    # Odd partials cannot be explained by the higher octave alone.
    odd = full[::2].sum() / full.sum()
    strong = np.count_nonzero(full >= 0.25 * full.max())
    return float(main.sum() / full.sum()), float(spread.sum() / full.sum()), odd, strong


def recover(events, combined, bus, side, lead, playable, first, tempo):
    """Require independent lead context for repeats and simultaneous octaves."""
    from .transcribe import _attack

    if not events or not combined:
        return events, 0
    anchors = defaultdict(list)
    proposals = defaultdict(list)
    occupied = set()

    def cell(t):
        return round((t - first) * tempo / 15)

    for t, _, p, *_ in sorted(events, key=lambda n: n[0]):
        anchors[p].append(t)
        occupied.add((cell(t), p))
    for t, _, p, *_ in sorted(combined, key=lambda n: n[0]):
        proposals[p].append(t)

    def count(times, t, radius):
        return bisect_right(times, t + radius) - bisect_left(times, t - radius)

    added = []
    for t, end, p, level, bends in sorted(combined, key=lambda n: -n[3]):
        if p not in playable or (cell(t), p) in occupied or count(anchors[p], t, 0.068):
            continue
        if not count(anchors[p], t, 1.25):
            continue
        repeated = count(anchors[p], t, 0.41)
        # Two detectors can place the same slow attack a few frames apart.
        # Allow the closer spacing only inside an established fast run.
        if repeated < 3 and count(anchors[p], t, 0.1):
            continue
        higher = count(proposals[p + 12], t, 0.055)
        octave = higher or count(proposals[p - 12], t, 0.055)
        strikes = count(proposals[p], t, 1.25)
        # For a run of power chords one voice may be almost absent in the
        # lead. Require its fifth or octave to survive on the same stroke.
        chord = strikes >= 4 and any(
            count(anchors[q], t, 0.065) and count(proposals[q], t, 0.065)
            for q in (p - 7, p + 7, p + 12)
        )
        if not octave and not chord and (repeated < 2 or strikes < 3):
            continue
        support = _support(bus, side, lead, t, p)
        if support is None:
            continue
        share, spread, odd, strong = support
        if (higher and odd < 0.3) or strong < 3:
            continue
        if chord and strong >= 4:
            if share < 0.32 or spread > 0.5:
                continue
        elif share < 0.4 or spread > 0.45:
            continue
        if spread < 0.04 and share < 0.7:
            continue
        attack = _attack(lead, t, p)
        if not attack or not (attack[2] or max(attack[:2]) > 1.4):
            continue
        if any(q == p and abs(s - t) < 0.068 for s, _, q, *_ in added):
            continue
        added.append((t, end, p, min(level, 0.6), bends))
        occupied.add((cell(t), p))
    return (clip_repeats(events + added), len(added)) if added else (events, 0)
