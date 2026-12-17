"""Infer unpitched scratches and short, pitched palm-muted runs separately."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
from scipy.fft import irfft, rfft
from scipy.signal import find_peaks

from . import mute_model, strokes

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
        if decay > 0.45:
            # A real octave can ring through a dead middle string. Inspect
            # only coincident octave pairs in the second pass below.
            if (
                decay < 1.2
                and tail < 1.4
                and attack[j] > 0.55 * energy[j]
                and high[j].sum() > 8 * attack[j]
            ):
                yield i * HOP / RATE, None, "octave"
            continue
        # A pitched note may ring through the stroke. The median across the
        # upper band rejects narrow harmonics that dominate the RMS tail.
        burst = np.median(high[i : i + 7], axis=1).max()
        fading = burst > 0 and np.median(high[j + 10 : j + 18]) < 0.24 * burst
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
        elif broadband and spread > 9.1 and periodic < 0.56 and fading and decay < 0.28:
            yield t, None, "overlay"
        elif (
            decay < 0.20
            and np.median(high[i - 9 : i - 3]) < 0.50 * burst
            and spread > 7.8
            and tail < 0.55
            and periodic >= 0.65
            and attack[j] > 0.38 * energy[j]
            and attack[j] < 0.75 * energy[j]
            and energy[j] <= 1.7 * energy[i - 9 : i - 3].mean()
        ):
            yield t, None, "brush"


def _damped(y, index, pitch):
    """Check that a short, damped envelope belongs to this particular pitch."""
    if index < 882 or index + 3308 > len(y):
        return False
    clip = y[index - 882 : index + 3308]
    windows = np.lib.stride_tricks.sliding_window_view(clip, 882)[::HOP]
    z = abs(rfft(windows * np.hanning(882).astype("f"), 2048))
    energy = np.linalg.norm(z, axis=1)
    peak = int(energy[:15].argmax())
    maximum = energy[peak]
    if maximum < 0.15 or energy[peak + 8 : peak + 14].mean() > 0.62 * maximum:
        return False
    # An abruptly gated short pluck lacks differential treble damping. Check
    # energy before the gate and verify that harmonics actually survive it.
    high = np.linalg.norm(z[:, 100:500], axis=1)
    if high[:15].max() < 0.035 * maximum:
        return False
    if high[peak + 8 : peak + 14].mean() > 0.14 * high[:15].max() or high[:15].max() > 0.86 * maximum:
        return False
    f = 440 * 2 ** ((pitch - 69) / 12)
    bins = np.rint(f * np.arange(1, 7) * 2048 / RATE).astype(int)
    if bins[-1] + 2 >= z.shape[1]:
        return False
    attack = z[peak : peak + 6].mean(0)
    harmonics = attack[bins[:, None] + np.arange(-2, 3)].max(1)
    if harmonics[0] < 0.22 * attack.max() or np.count_nonzero(harmonics > 0.15 * attack.max()) < 2:
        return False
    tail = z[peak + 7 : peak + 12].mean(0)
    fundamental = tail[bins[0] - 2 : bins[0] + 3].max()
    return fundamental > max(0.36 * tail.max(), 0.012 * attack.max())


def _palm_positions(score, detected):
    """Short, heavily damped tones give the sustain-based string model very
    little evidence. Try a lower position for isolated runs stuck high on
    the neck. Keep every unrelated string reservation in the search.
    """
    from .fretting import assign

    high = set()
    run = []
    for n in sorted(detected, key=lambda note: note.start):
        if run and n.start - run[-1].start > 0.85:
            run.clear()
        if n.source != "audio" or n.locked or n.fret < 8:
            run.clear()
            continue
        run.append(n)
        if len(run) >= 4:
            high.update(item.id for item in (run if len(run) == 4 else [n]))
    if not high:
        return
    notes = [n.model_copy(update={"locked": n.id not in high}) for n in score.notes]
    trial = score.model_copy(update={"notes": notes, "warnings": []})
    costs = {
        n.id: {p.string: 0.25 * p.fret for p in score.positions(n.pitch)}
        for n in detected
        if n.id in high
    }
    assign(trial, preferences=costs, timbre_weight=0.12)
    if any(n.string is None for n in notes if n.id in high):
        return
    for old, new in zip(score.notes, notes, strict=True):
        if old.id in high:
            old.string, old.fret = new.string, new.fret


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
                    item.technique_confidence = 0.64
                    count += 1
    return count


def _sweep(near, ranked):
    """An octave double stop suggests the two outside strings. For a narrow
    chord, center a short sweep on the active strings, avoiding the bass and
    treble extremes unless they are actually present in the phrase.
    """
    shapes = defaultdict(dict)
    for n in near:
        shapes[n.beat][n.string] = n.pitch
    octaves = Counter(
        (s, s + 2)
        for shape in shapes.values()
        for s, pitch in shape.items()
        if pitch - shape.get(s + 2, pitch) == 12
    )
    if octaves:
        return octaves.most_common(1)[0][0]
    if len(shapes) < 5:
        return ()
    if len(ranked) < 2:
        # Consecutive scratches beside a run on a single treble string can
        # still sweep its two bass-side neighbors. Require a repeated shape.
        if ranked[0] in (2, 3, 4):
            middle = max(3, ranked[0])
            return (middle - 1, middle, middle + 1)
        return ()
    s, other = ranked[:2]
    if abs(s - other) > 2:
        return ()
    if abs(s - other) == 2:
        return (s, other)
    middle = min(4, max(3, s))
    if min(s, other) == 1 or max(s, other) == 6:
        return (s, other)
    return (middle - 1, middle, middle + 1)


def _quiet_attacks(y, model):
    """Single dead strings often have enough periodicity to escape the noise gate."""
    energy = np.linalg.norm(y[: len(y) // HOP * HOP].reshape(-1, HOP), axis=1)
    if len(energy) < 40 or energy.max() < 0.002:
        return
    flux = np.maximum(energy[3:] - energy[:-3], 0)
    peaks = find_peaks(flux, distance=21, prominence=np.percentile(energy, 95) * 0.09)[0] + 3
    for j in peaks:
        # Maximum energy follows the first contact. Use the same pre-roll
        # as in training; retain the physical onset for media playback.
        index = j * HOP - round(0.028 * RATE)
        k = index - mute_model.BEFORE
        if k < 0 or k + mute_model.SAMPLES > len(y) or j + 26 > len(energy):
            continue
        peak = energy[j : j + 6].max()
        if (
            peak < 0.002
            or energy[j - 8 : j - 3].mean() > 0.12 * peak
            or energy[j + 19 : j + 26].mean() > 0.48 * peak
        ):
            continue
        q = mute_model.predict(model, y[k : k + mute_model.SAMPLES])
        if q[6] >= 0.99 and q[:6].max() >= 0.65:
            yield index / RATE, q


def _group(ranked, shape, q, adjacent):
    """Constrain the six independent predictions to the local playing position.

    Distortion and stem separation can shift all scores towards one outer
    string. Treat those votes as direction only if the string is out of reach.
    """
    best = ranked[0]
    top = int(np.argmax(q[:6])) + 1
    if not shape:
        if adjacent and q[top - 1] > 0.55 and top in ranked[:3]:
            return tuple(sorted({top, best, (top + best) // 2})) if abs(top - best) <= 3 else ()
        return ()
    if adjacent:
        if len(shape) == 2 and abs(shape[0] - shape[1]) == 2:
            middle = (shape[0] + shape[1]) // 2
            if top > max(shape) and q[top - 1] > 0.65 and middle >= 3 and top in ranked[:3]:
                return (middle, middle + 1, middle + 2)
            if best not in shape and best == middle:
                return (middle - 1, middle, middle + 1)
        return shape
    if len(shape) == 2 and abs(shape[0] - shape[1]) == 2 and set(ranked[:2]) == set(shape):
        return shape
    if len(ranked) <= 2 and len(shape) == 3 and best in (2, 3, 4) and q[6] > 0.95:
        return (max(shape),)
    if best in (2, 3, 4) and top > best and q[top - 1] > 0.50:
        # Direct the stroke to the adjacent bass string. An isolated hit
        # beside an active melody is often just a single muted string.
        if len(ranked) <= 2:
            return (max(shape),)
        return (best, best + 1)
    if best == 3 and 4 in ranked[:2] and q[2] > 0.35:
        return (3, 4)
    return ()


def _scratches(score, pending, anchors, section, predictions=None, quiet=(), octaves=()):
    # Weak attacks and mixed chords cannot corroborate one another. Count
    # distinct, independently detected strokes on otherwise empty beats.
    ordered = sorted(anchors)
    radius = 4 * score.meter
    marks = {}
    times = {}
    sweeps = {}
    selected = {}
    for beat, t, context, ranked, shape in pending:
        count = bisect_right(ordered, beat + radius) - bisect_left(ordered, beat - radius)
        repeated = count >= 4
        if (context and not repeated) or beat in marks:
            continue
        if context == "both" and (not ordered or not ordered[0] < beat < ordered[-1]):
            continue
        best = ranked[0]
        # When a sustained string is busy, try its neighbor toward the middle
        # of the strum, then other strings heard in the phrase. Emit one X.
        middle = best + 1 if best <= 3 else best - 1
        marks[beat] = tuple(dict.fromkeys((best, middle, *ranked))) if repeated else (best,)
        times[beat] = t
        if repeated and shape:
            selected[beat] = shape
    for beat, shape in selected.items():
        if any(beat + delta in marks for delta in (-0.25, 0.25, -0.125, 0.125)):
            sweeps[beat] = shape
    evidence = {}
    for beat, t, _, ranked, shape in pending:
        if times.get(beat) != t or beat not in (predictions or {}):
            continue
        q = predictions[beat]
        if (
            q[6] < 0.65
            or bisect_right(ordered, beat + radius) - bisect_left(ordered, beat - radius) < 4
        ):
            continue
        adjacent = any(beat + d in marks for d in (-0.25, 0.25, -0.125, 0.125))
        group = _group(ranked, shape, q, adjacent)
        if not group:
            continue
        sweeps[beat] = group
        for string in group:
            evidence[beat, string] = round(
                float(0.35 * q[6] + 0.3 * q[string - 1] + 0.2 * (string in shape)), 3
            )
    # Isolated, near-silent attacks require an independent run of evidence.
    # A single palm mute with a fast decay must not create a new stroke.
    quiet_beats = sorted({beat for beat, _, _ in quiet})
    for beat, t, q in quiet:
        if (
            beat in marks
            or bisect_right(quiet_beats, beat + radius) - bisect_left(quiet_beats, beat - radius) < 4
        ):
            continue
        best = int(np.argmax(q[:6])) + 1
        marks[beat] = (best,)
        times[beat] = t
        evidence[beat, best] = round(float(q[best - 1]), 3)
    # Multiple flux peaks in one grid cell cannot confirm one another.
    octave_times = defaultdict(list)
    for beat, t, string in octaves:
        octave_times[string].append((t, beat))
    for beat, t, string in octaves:
        dates = octave_times[string]
        start = bisect_right(dates, (t - 0.42, float("inf")))
        stop = bisect_left(dates, (t + 0.42,))
        repeated = any(other != beat for _, other in dates[start:stop])
        k = bisect_left(ordered, beat)
        if (
            beat not in marks
            and 0 < k < len(ordered)
            and ordered[k] - ordered[k - 1] <= score.meter * 1.5
            and any(
                key in (predictions or {}) and predictions[key][6] >= 0.6
                for key in ordered[k - 1 : k + 1]
            )
            and repeated
        ):
            marks[beat] = (string,)
            times[beat] = t
    if marks:
        strokes.apply(score, marks, {}, section, audio=times, sweeps=sweeps, evidence=evidence)


def _resolve_quiet(score, events, eligible, section):
    """Reject spurious short pitch estimates only in repeated, isolated DN runs.

    A muted string still resonates. The pitch tracker often assigns that
    resonance a low-confidence note and the decay test then suggests P.M.
    Require a single unprotected attack, no chord or competing reservation,
    and at least six independent model detections nearby before replacing it.
    """
    from ..domain.legato import endpoints

    if len(events) < 6:
        return 0
    by_time = sorted(score.notes, key=lambda n: n.start)
    starts = [n.start for n in by_time]
    dates = [t for _, t, _ in events]
    excluded = endpoints(score.notes)
    by_beat = Counter(n.beat for n in score.notes)
    occupied = defaultdict(list)
    for n in sorted(score.notes, key=lambda n: n.beat):
        if n.string:
            occupied[n.string].append((n.beat, n.beat + n.length, n.id))
    lo, hi = section or (0, score.duration)
    changed = 0
    for _, t, q in events:
        if bisect_right(dates, t + 4) - bisect_left(dates, t - 4) < 6:
            continue
        nearby = by_time[bisect_left(starts, t - 0.08) : bisect_right(starts, t + 0.08)]
        if len(nearby) != 1:
            continue
        n = nearby[0]
        string = int(np.argmax(q[:6])) + 1
        if (
            n.id not in eligible
            or n.id in excluded
            or by_beat[n.beat] != 1
            or n.confidence > 0.70
            or n.end - n.start > 0.24
            or not lo <= n.start < hi
            or not lo <= t < hi
            or n.technique == "dead"
        ):
            continue
        row = occupied[string]
        k = bisect_left(row, (n.beat,))
        length = min(0.25, n.length)
        if any(
            a < n.beat + length and b > n.beat and key != n.id
            for a, b, key in row[max(0, k - 1) : k + 1]
        ):
            continue
        # Release the old string and any excess notated sustain immediately.
        previous = occupied[n.string]
        previous.pop(bisect_left(previous, (n.beat,)))
        row.insert(k, (n.beat, n.beat + length, n.id))
        n.string, n.fret, n.pitch = string, 0, score.tuning[string - 1] + score.capo
        n.technique, n.technique_source = "dead", "mute_model"
        n.technique_confidence = round(float(q[string - 1]), 3)
        n.start, n.end, n.length = t, min(t + 0.085, score.duration), length
        n.candidates, n.string_scores = [], None
        changed += 1
    return changed


def apply(score, path, section=None, *, detect_x=True, progress=None):
    """Estimate muted strings without displacing any sounding attack."""
    from .transcribe import _read_segment

    notes = sorted(
        (n for n in score.notes if n.string and n.technique != "dead"), key=lambda n: n.start
    )
    model = mute_model.load() if detect_x else None
    if not notes and model is None:
        return
    starts = [n.start for n in notes]
    beats = defaultdict(list)
    for n in score.notes:
        beats[n.beat].append(n)
    origin = score.beats[0] if score.beats else 0
    grid = 15 / score.bpm
    lo, hi = section or (0, score.duration)
    muted = defaultdict(list)
    damped = []
    ordinal = {}
    indices = Counter()
    for n in notes:
        ordinal[n.id] = indices[n.string]
        indices[n.string] += 1
    anchors = set()
    predictions = {}
    quiet = []
    isolated = []
    eligible = {n.id for n in notes if not n.locked and n.source == "audio" and not n.technique}
    octaves = []
    pending = []
    with sf.SoundFile(path) as track:
        for begin in np.arange(lo, hi, 15.0):
            if progress:
                progress((begin - lo) / (hi - lo))
            offset = max(0, begin - 0.25)
            y = _read_segment(track, offset, min(begin + 15.25, score.duration), RATE)
            end = min(begin + 15, hi)
            for n in notes[bisect_left(starts, begin) : bisect_left(starts, end)]:
                if n.locked or n.source == "manual" or n.technique or n.pitch > 79:
                    continue
                if _damped(y, round((n.start - offset) * RATE), n.pitch):
                    n.technique = "palm_mute"
                    n.technique_confidence = 0.74
                    damped.append(n)
            if model is not None:
                for relative, q in _quiet_attacks(y, model):
                    t = offset + relative
                    beat = round((t - origin) / grid) / 4
                    if not begin <= t < end or beat < 0:
                        continue
                    isolated.append((beat, t, q))
                    if beats.get(beat):
                        continue
                    if bisect_left(starts, t - 0.09) == bisect_right(starts, t + 0.09):
                        quiet.append((beat, t, q))
            if not notes:
                continue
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
                        muted[n.string].append((ordinal[n.id], n))
                    continue
                beat = round((t - origin) / grid) / 4
                if not detect_x or beat < 0:
                    continue
                near = [n for n in notes[max(0, k - 8) : k + 8] if abs(n.start - t) < 1.4]
                if len(near) < 2:
                    continue
                row = beats.get(beat, ())
                if kind == "octave":
                    if model is None or any(
                        n.locked or n.source == "manual" or n.technique for n in row
                    ):
                        continue
                    notes_by_string = {
                        n.string: n.pitch for n in row if n.string and n.technique is None
                    }
                    for string, pitch in notes_by_string.items():
                        if (
                            pitch - notes_by_string.get(string + 2, pitch) == 12
                            and string + 1 not in notes_by_string
                        ):
                            octaves.append((beat, t, string + 1))
                    continue
                coincident = bool(row) or any(abs(n.start - t) < 0.062 for n in near)
                if coincident and (
                    kind == "weak" or any(n.locked or n.source == "manual" or n.technique for n in row)
                ):
                    continue
                context = "repeated" if coincident or kind == "weak" else None
                if kind in ("overlay", "brush") or (coincident and kind == "isolated"):
                    if len(row) > 1:
                        continue
                    context = "both"
                if context is None:
                    anchors.add(beat)
                ranked = Counter(n.string for n in sorted(near, key=lambda n: abs(n.start - t)))
                order = [s for s, _ in ranked.most_common()]
                if model is not None:
                    index = round((relative - 0.028) * RATE) - mute_model.BEFORE
                    if index >= 0 and index + mute_model.SAMPLES <= len(y):
                        clip = y[index : index + mute_model.SAMPLES]
                        if abs(clip).max() > 0.0001:
                            predictions.setdefault(beat, mute_model.predict(model, clip))
                if kind == "brush" and (beat not in predictions or predictions[beat][6] < 0.55):
                    continue
                pending.append((beat, t, context, order, _sweep(near, order)))
    count = len(damped) + _palm_runs(muted)
    before = sum(n.technique == "palm_mute" for n in notes)
    changed = _resolve_quiet(score, isolated, eligible, section)
    if changed:
        # A reclassified single attack already occupies this beat. Do not
        # add another X from the high-frequency burst of the same attack.
        resolved = {n.beat for n in notes if n.technique == "dead"}
        pending = [item for item in pending if item[0] not in resolved]
        count -= before - sum(n.technique == "palm_mute" for n in notes)
        score.warnings.append(f"逐弦模型将连续闷音中的 {changed} 个短促音高候选改判为 X，请核对。")
    _palm_positions(score, [n for n in damped if n.technique == "palm_mute"])
    if count:
        score.warnings.append(f"有 {count} 个音可能是掌根闷奏 P.M.，保留了音高和品位。")
    if pending or quiet:
        _scratches(score, pending, anchors, section, predictions, quiet, octaves)
