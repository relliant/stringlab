"""Resolve discrete left-hand pitch changes after the last fingering pass."""

from bisect import bisect_right
from collections import defaultdict
from itertools import groupby, pairwise

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from ..domain.legato import LEGATO, endpoints

RATE = 22050
WINDOW = np.hanning(882).astype("f")


def _frames(y, center):
    clip = y[center - 2200 : center + 2200]
    frames = np.lib.stride_tricks.sliding_window_view(clip, len(WINDOW))[::110]
    return abs(rfft(frames * WINDOW, 2048))


def _evidence(source, target, old, new):
    # Compare only partials that distinguish the two pitches. A sustained
    # chord or a single note with a fading overtone cannot establish a step.
    f = 440 * 2 ** ((np.array([old, new]) - 69) / 12)
    bins = np.rint(f[:, None] * np.arange(1, 10) * 2048 / RATE).astype(int)
    harmonic = (abs(np.arange(target.shape[1]) - bins[:, :, None]) < 2.6).any(axis=1)
    unique = harmonic & ~harmonic[::-1]
    energy = np.linalg.norm(target, axis=1)
    origin = np.linalg.norm(source, axis=1).max()
    if origin < 0.15 or energy.max() < 0.15:
        return None
    difference = (
        np.linalg.norm(target[:, unique[0]], axis=1) - np.linalg.norm(target[:, unique[1]], axis=1)
    ) / (energy + 1e-6)
    # Search ±50 ms around the transcribed onset for the strongest exchange.
    j = 6 + int(np.argmax((difference[:-6] - difference[6:])[3:23]))
    left, right, region = slice(j - 6, j - 2), slice(j + 3, j + 7), slice(j - 6, j + 7)
    before, after = difference[left].mean(), -difference[right].mean()
    sustain = energy[left].mean()
    if min(before, after) < 0.075 or before + after < 0.45 or sustain < 0.46 * origin:
        return None
    if (
        not 0.28 * sustain < energy[right].mean() < 1.85 * sustain
        or energy[region].min() < 0.31 * sustain
    ):
        return None
    # A slide can pause on an intermediate fret. Inspect the upper harmonics
    # where adjacent semitones are resolvable in a 40 ms window.
    if abs(old - new) > 1:
        steps = np.arange(min(old, new), max(old, new) + 1)
        freqs = 440 * 2 ** ((steps - 69) / 12)
        partials = np.arange(3, 9)
        partials = partials[partials * freqs[-1] < RATE / 2]
        if len(partials) >= 2:
            k = np.rint(freqs[:, None] * partials * 2048 / RATE).astype(int)
            ridges = np.linalg.norm(target[region, k], axis=2)
            outer = ridges[:, [0, -1]].max(axis=1)
            inner = ridges[:, 1:-1].max(axis=1)
            if np.count_nonzero(inner > np.maximum(outer, outer.max() * 0.2)) >= 2:
                return None
    # A pick produces a new, broadband onset, even when a compressor keeps
    # the RMS flat. Compare both to the source attack and the local sustain.
    noise = np.median(target[:, 160:550], axis=1)
    first = np.median(source[:, 160:550], axis=1).max()
    treble = np.linalg.norm(target[:, 180:580], axis=1)
    floor = 0.001 * sustain
    peak = noise[region].max()
    burst = peak / max(noise[left].mean(), floor)
    renewal = peak / max(first, floor)
    rise = treble[region].max() / max(treble[left].mean(), 0.025 * sustain)
    if burst > 3 or rise > 1.7 or renewal > 1.5:
        return None
    if abs(old - new) >= 3 and (burst > 1.7 or renewal > 0.8):
        return None
    if burst > 1.85 and renewal > 0.85 and rise > 1.25:
        return None
    return float(
        np.clip(
            0.50 + 0.24 * (before + after) + 0.12 * (1 - renewal) - 0.06 * max(0, rise - 1), 0.4, 0.9
        )
    )


def apply(score, path, section=None, *, covered=()):
    """Require acoustic continuity before joining adjacent attacks. Move only
    an inferred destination and never jump across a rest or a muted string.
    """
    from .transcribe import _read_segment

    lo, hi = section or (0, score.duration)
    fixed = endpoints(score.notes)
    starts = defaultdict(list)
    rows = []
    for _, notes in groupby(sorted(score.notes, key=lambda n: n.beat), key=lambda n: n.beat):
        row = [n for n in notes if n.string]
        for n in row:
            starts[n.string].append(n.beat)
        if row:
            rows.append(row)
    if len(rows) < 2:
        return 0
    count = 0
    with sf.SoundFile(path) as track:
        for i, (row, following) in enumerate(pairwise(rows)):
            pitched = [n for n in row if n.technique != "dead"]
            if len(pitched) > 1:
                destinations = {n.string for n in following if n.technique is None}
                pitched = [n for n in pitched if n.string in destinations]
            if len(pitched) != 1:
                continue
            a = pitched[0]
            if (
                a.technique not in (None, *LEGATO)
                or a.locked
                or a.source == "manual"
                or a.id in fixed
                or not lo <= a.start < hi
            ):
                continue
            choices = [
                b
                for b in following
                if b.technique is None
                and not b.locked
                and b.source != "manual"
                and b.id not in fixed
                and lo <= b.start < hi
                and 1 <= abs(a.pitch - b.pitch) <= 4
            ]
            if len(choices) != 1:
                continue
            b = choices[0]
            if a.beat in covered and b.beat in covered:
                continue
            moving = a.string != b.string
            width = b.beat - a.beat
            if (
                not 0.075 <= b.start - a.start <= 0.48
                or not -0.16 <= b.start - a.end <= 0.005
                or b.end - b.start < 0.095
                or a.length < width - 0.001
            ):
                continue
            if a.start < 0.105 or b.start + 0.1 > score.duration:
                continue
            turn = i + 2 < len(rows) and any(
                n.pitch == a.pitch
                and n.string == a.string
                and n.technique != "dead"
                and n.beat == b.beat + b.length
                for n in rows[i + 2]
            )
            # Chromatic steps are particularly ambiguous with slides. Demand
            # some overlap in the physical envelopes, even if notation abuts.
            if abs(a.pitch - b.pitch) == 1 and a.end <= b.start + 0.005:
                continue
            if moving:
                fret = b.pitch - score.tuning[a.string - 1] - score.capo
                if (
                    b.source != "audio"
                    or abs(a.string - b.string) != 1
                    or not 0 <= fret <= 24 - score.capo
                    or len(following) != 1
                    or b.start > a.end + 0.001
                ):
                    continue
                times = starts[a.string]
                k = bisect_right(times, a.beat)
                if k < len(times) and times[k] < b.beat + b.length - 0.001:
                    continue
                if a.length > width and (a.source != "audio" or (a.end - b.start > 0.085 and not turn)):
                    continue
            elif abs(a.length - width) > 0.001:
                continue
            start = a.start - 0.105
            y = _read_segment(track, start, b.start + 0.105, RATE)
            center = round((b.start - start) * RATE)
            if center + 2200 > len(y):
                continue
            confidence = _evidence(
                _frames(y, round(0.105 * RATE)), _frames(y, center), a.pitch, b.pitch
            )
            if confidence is None:
                continue
            if moving:
                if not turn and (confidence < 0.69 or b.start >= a.end - 0.005):
                    continue
                b.string, b.fret = a.string, fret
                a.length = width
            b.technique = "hammer" if b.pitch > a.pitch else "pull"
            b.legato_from = a.id
            b.technique_confidence = round(confidence, 3)
            count += 1
    if count:
        score.warnings.append(
            f"根据同弦音高过渡与拨弦瞬态推断了 {count} 处击勾弦，请核对来源音和指法。"
        )
    return count
