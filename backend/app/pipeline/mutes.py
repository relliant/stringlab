"""Infer unpitched scratches and short, pitched palm-muted runs separately."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from scipy.fft import irfft, rfft
from scipy.signal import find_peaks

from . import strokes

RATE = 22050
HOP = 110


def _transients(y):
    # A 40 ms window and ~5 ms hop resolve the high-band burst and the
    # subsequent loss of energy. Compare ratios, not recording loudness.
    if len(y) < RATE * 0.16:
        return
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, 441), 882)[::HOP]
    spectrum = abs(rfft(windows * np.hanning(882).astype("f"), 1024))
    high = spectrum[:, 45:310]
    flux = np.maximum(0, high[3:] - high[:-3]).sum(1)
    peaks = find_peaks(flux, distance=15, prominence=max(0.02, np.percentile(flux, 90) * 0.22))[0] + 3
    peaks = peaks[(peaks > 10) & (peaks < len(spectrum) - 25)]
    if not len(peaks):
        return
    energy = np.linalg.norm(spectrum, axis=1)
    attack = np.linalg.norm(high, axis=1)
    floor = max(0.15, np.median(energy[peaks]) * 0.32)
    for i in peaks:
        j = i + np.argmax(attack[i : i + 7])
        if energy[j] < floor or attack[j] < 0.015 * energy[j]:
            continue
        tail = energy[j + 10 : j + 18].mean() / energy[j]
        decay = attack[j + 10 : j + 18].mean() / attack[j]
        if tail > 0.80 or decay > 0.46:
            continue
        ac = irfft(spectrum[j] ** 2)
        periodic = ac[34:260].max() / ac[0]
        spread = high[j].sum() / attack[j]
        t = i * HOP / RATE
        # A ringing string can remain periodic behind the scratch. In that
        # case require a broader spectrum and a much steeper two-band decay.
        scratch = periodic < 0.80 and spread > 9.4 and decay < 0.24 and tail < 0.42
        broadband = (
            spread > 8
            and attack[j] > 0.50 * energy[j]
            and np.linalg.norm(spectrum[j, 310:]) < 0.25 * energy[j]
        )
        if broadband and decay < 0.43 and tail < 0.63 and (periodic < 0.58 or scratch):
            clear = periodic < 0.45 and spread > 9 and decay < 0.28 and tail < 0.50
            yield t, None, "clear" if clear else "isolated"
        elif (
            periodic > 0.53
            and tail < 0.57
            and decay < 0.35
            and energy[j] > 1.7 * energy[i - 9 : i - 3].mean()
        ):
            # Verify that the attack actually supports the assigned low pitch.
            yield t, spectrum[j].copy(), "pitched"
        elif (
            broadband
            and spread > 8.5
            and (
                (periodic < 0.72 and decay < 0.35 and tail < 0.63) or (periodic < 0.50 and decay < 0.20)
            )
        ):
            yield t, None, "weak"


def _palm_runs(notes):
    count = 0
    for hits in notes.values():
        run = []
        previous = -1
        for idx, n in hits:
            if run and (idx != previous + 1 or not 0.065 <= n.start - run[-1].start <= 0.48):
                run.clear()
            previous = idx
            run.append(n)
            if len(run) >= 3:
                # Once three notes establish the run, extend it one at a time.
                for item in run if len(run) == 3 else (n,):
                    item.technique = "palm_mute"
                    count += 1
    return count


def _scratches(score, pending, anchors, section):
    # Weak attacks and mixed chords cannot corroborate one another. Count
    # distinct, independently detected strokes on otherwise empty beats.
    ordered = sorted(anchors)
    radius = 4 * score.meter
    marks = {}
    times = {}
    for beat, t, needs_context, ranked in pending:
        count = bisect_right(ordered, beat + radius) - bisect_left(ordered, beat - radius)
        repeated = count >= 4
        if (needs_context and not repeated) or beat in marks:
            continue
        best = ranked[0]
        # When a sustained string is busy, try its neighbor toward the middle
        # of the strum, then other strings heard in the phrase. Emit one X.
        middle = best + 1 if best <= 3 else best - 1
        marks[beat] = tuple(dict.fromkeys((best, middle, *ranked))) if repeated else (best,)
        times[beat] = t
    if marks:
        strokes.apply(score, marks, {}, section, audio=times)


def apply(score, path, section=None, *, detect_x=True, progress=None):
    """An X has no defensible pitch. Estimate one representative string from
    nearby fingerings and leave occupied strings and pitched detections alone.
    """
    from .transcribe import _read_segment

    notes = sorted(
        (n for n in score.notes if n.string and n.technique != "dead"), key=lambda n: n.start
    )
    if not notes:
        return
    starts = [n.start for n in notes]
    beats = defaultdict(list)
    for n in score.notes:
        beats[n.beat].append(n)
    origin = score.beats[0] if score.beats else 0
    grid = 15 / score.bpm
    lo, hi = section or (0, score.duration)
    muted = defaultdict(list)
    anchors = set()
    pending = []
    with sf.SoundFile(path) as track:
        for begin in np.arange(lo, hi, 15.0):
            if progress:
                progress((begin - lo) / (hi - lo))
            offset = max(0, begin - 0.25)
            y = _read_segment(track, offset, min(begin + 15.25, score.duration), RATE)
            for relative, partials, kind in _transients(y):
                t = offset + relative
                if not begin <= t < min(begin + 15, hi):
                    continue
                k = bisect_left(starts, t)
                if partials is not None:
                    idx = min((max(0, k - 1), min(k, len(notes) - 1)), key=lambda j: abs(starts[j] - t))
                    n = notes[idx]
                    if (
                        n.locked
                        or n.technique
                        or n.source == "manual"
                        or not lo <= n.start < hi
                        or n.string < 4
                        or abs(n.start - t) > 0.048
                        or n.end - n.start > 0.23
                    ):
                        continue
                    f = 440 * 2 ** ((n.pitch - 69) / 12)
                    bins = np.rint(f * np.arange(1, 7) * 1024 / RATE).astype(int)
                    if bins[-1] + 1 >= len(partials):
                        continue
                    strength = partials[bins[:, None] + np.arange(-1, 2)].max(1)
                    if (
                        strength[0] > 0.24 * partials.max()
                        and np.count_nonzero(strength > 0.15 * partials.max()) >= 2
                    ):
                        muted[n.string].append((idx, n))
                    continue
                beat = round((t - origin) / grid) / 4
                if not detect_x or beat < 0:
                    continue
                near = [n for n in notes[max(0, k - 8) : k + 8] if abs(n.start - t) < 1.4]
                if len(near) < 2:
                    continue
                row = beats.get(beat, ())
                coincident = bool(row) or any(abs(n.start - t) < 0.062 for n in near)
                if coincident and (
                    kind != "clear" or any(n.locked or n.source == "manual" or n.technique for n in row)
                ):
                    continue
                needs_context = coincident or kind == "weak"
                if not needs_context:
                    anchors.add(beat)
                ranked = Counter(n.string for n in sorted(near, key=lambda n: abs(n.start - t)))
                pending.append((beat, t, needs_context, [s for s, _ in ranked.most_common()]))
    count = _palm_runs(muted)
    if count:
        score.warnings.append(f"有 {count} 个短促的连续低音可能是掌根闷奏 P.M.，保留了音高和品位。")
    if pending:
        _scratches(score, pending, anchors, section)
