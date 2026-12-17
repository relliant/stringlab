"""Route strongly compressed guitar to a dedicated onset/sustain decoder."""

import itertools
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .. import store
from . import polyphonic
from .attacks import clip_repeats
from .polyphonic import LOW, SR

NAME = "drive.onnx"


def load():
    return polyphonic.load(store.DATA / "weights" / NAME)


class Specialist:
    """Keep a failed session out of later chunks in the same transcription."""

    def __init__(self, model, *, separated=False):
        self.model = model
        self.separated = separated
        self.failed = False
        self.used = False

    def review(self, y, output, times, offset, notes, playable):
        self.used = False
        # A partial score can reflect separation artifacts on clean guitars.
        # Switching decoders replaces a whole chunk, so require full support
        # from both the waveform and the spectral spread for this fallback.
        if self.failed or not (compressed(y) or (self.separated and saturation(y, SR) >= 1.0)):
            return None
        try:
            maps = polyphonic.predict(y, output, times, offset, self.model)
        except polyphonic.PredictionError:
            self.failed = True
            return None
        events = decode(y, times, maps, notes, playable)
        self.used = bool(events)
        return events


def saturation(y, rate):
    """Estimate sustained clipping even after a separation mask changes peak levels."""
    size = rate // 20
    if len(y) < 8 * size:
        return 0.0
    frames = y[: len(y) // size * size].reshape(-1, size)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    voiced = rms > max(1e-5, 0.15 * rms.max())
    if voiced.sum() < 8:
        return 0.0
    frames = frames[voiced] / rms[voiced, None]
    # A broadband signal alone can be pick noise. Require a persistently
    # flattened waveform as well. Compare the same 0–11 kHz at both rates.
    fullness = np.median(np.abs(frames).mean(axis=1))
    if fullness <= 0.8:
        return 0.0
    spectrum = abs(rfft(frames * np.hanning(size).astype(np.float32), axis=1))[:, :551]
    spread = np.median(spectrum.sum(1) / np.linalg.norm(spectrum, axis=1).clip(min=1e-6))
    return float(np.clip((spread - 7.0) / 0.5, 0, 1) * np.clip((fullness - 0.8) / 0.015, 0, 1))


def compressed(y):
    # Use non-silent windows so rests don't dilute the ratio. Ignore an
    # occasional clipped transient, and avoid routing a nearly pure sine.
    size = SR // 10
    if len(y) < size * 4:
        return False
    frames = y[: len(y) // size * size].reshape(-1, size)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    sounding = rms > max(1e-5, rms.max() * 0.12)
    if sounding.sum() < 4:
        return False
    crest = np.max(np.abs(frames[sounding]), axis=1) / rms[sounding]
    return np.median(crest) < 1.85 and np.std(crest) > 0.01


def _sustain_end(times, active, row, col, duration):
    end = row + 4
    while end < len(times) and active[end : end + 3, col].max() >= 0.5:
        end += 1
    return float(times[end]) if end < len(times) else duration


def _join_swells(y, times, onset, active, events):
    # A compressed attack can take 100–200 ms to reach its full amplitude.
    # Keep the first onset if the same pitch rings through the entire swell
    # and for at least another second. A mute, another strong peak, or a
    # sudden level step provides contrary evidence for a real re-pluck.
    result = []
    last = {}
    for event in sorted(events, key=lambda n: n[0]):
        start, end, pitch, _, curve = event
        prev = last.get(pitch)
        if prev is not None:
            s, e, _, strength, bends = result[prev]
            if (
                0.065 <= start - s < 0.25
                and end - start >= 1
                and start <= e + 0.025
                and start + 0.06 < len(y) / SR
            ):
                a, b = np.searchsorted(times, [s, start])
                col = pitch - LOW
                sound = active[a : b + 10, col]
                peak = onset[max(0, b - 3) : b + 4, col].max()
                at = round(start * SR)
                frames = y[at - 1200 : at + 1200].reshape(10, 240)
                rms = np.sqrt(np.mean(frames**2, axis=1))
                if (
                    sound.min() > 0.5
                    and peak < 0.97
                    and rms.min() > 0.23 * rms.max()
                    and np.all(rms[1:] < 2 * rms[:-1])
                ):
                    result[prev] = (
                        s,
                        max(e, end),
                        pitch,
                        strength,
                        bends if bends is not None else curve,
                    )
                    continue
        last[pitch] = len(result)
        result.append(event)
    return clip_repeats(result)


def _attack_flux(y, times):
    """Short-window spectral rises relative to the local compressed background."""
    width = 768
    starts = np.maximum(0, np.rint(times * SR).astype(int))
    padded = np.pad(y, width // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[starts]
    magnitude = np.abs(rfft(frames * np.hanning(width).astype(np.float32), axis=1))
    level = max(np.sqrt(np.mean(y**2)) * 0.2, 1e-6)
    bands = np.log1p(magnitude[:, :250] / level)
    # Allow a partial to move by one bin without voting for a new attack.
    rise = bands[2:] - maximum_filter1d(bands[:-2], 3, axis=1)
    flux = np.pad(np.maximum(0, rise).mean(axis=1), 1)
    return flux / (0.04 + uniform_filter1d(flux, 35))


def _recover(y, times, onset, active, peaks, kept, playable, by_pitch, inferred):
    """Require independent evidence for one weak peak per picking gesture."""
    from .transcribe import _attack

    if len(kept) < 6 or len(times) < 11:
        return []
    strikes = []
    for start, *_ in kept:
        if not strikes or start - strikes[-1] > 0.055:
            strikes.append(start)
    # With at least one extra voice per two strikes, staggered chord tones
    # can look like missing melody attacks. Only fill existing strokes there.
    chords = len(kept) >= 1.5 * len(strikes)
    if not chords and len(strikes) < 2 * len(y) / SR:
        return []
    rows, cols = np.nonzero(peaks & (onset >= 0.76) & (onset < 0.92))
    if not len(rows):
        return []
    flux = _attack_flux(y, times)
    if np.median(flux) < 0.45:
        # Sparse transients separated by a quiet floor are already resolved
        # by the primary detector. Avoid chopping isolated sustained notes.
        return []
    starts = [event[0] for event in kept]
    added = []
    for idx in np.argsort(-onset[rows, cols]):
        row, col = int(rows[idx]), int(cols[idx])
        start, pitch = float(times[row]), LOW + col
        if playable is not None and pitch not in playable:
            continue
        if row < 5 or row + 5 >= len(times) or active[row : row + 7, col].mean() < 0.6:
            continue
        if flux[row - 3 : row + 4].max() < (1.2 if chords else 0.9):
            continue
        if any(abs(start - event[0]) < 0.08 for event in added):
            continue
        near = kept[bisect_left(starts, start - 0.09) : bisect_right(starts, start + 0.09)]
        if any(
            p == pitch or (pitch - p in (12, 19, 24, 28, 31, 34, 36, 38) and abs(start - s) < 0.07)
            for s, _, p, _, _ in near
        ):
            continue
        match = min(
            (n for _, n in by_pitch[pitch] if abs(n[0] - start) < 0.05),
            key=lambda n: abs(n[0] - start),
            default=None,
        )
        if chords:
            # Fill a repeated chord voice only at an independently heard stroke.
            peers = [p for s, _, p, _, _ in near if abs(start - s) <= 0.035]
            if (
                not peers
                or sum(abs(start - n[0]) <= 0.055 for n in near) >= 6
                or (pitch > max(peers) and match is None)
            ):
                continue
            context = kept[bisect_left(starts, start - 1.5) : bisect_right(starts, start + 1.5)]
            if active[row - 5 : row - 1, col].mean() < 0.5 or not any(n[2] == pitch for n in context):
                continue
        else:
            if any(abs(start - n[0]) < 0.08 for n in near):
                continue
            attack = _attack(y, start, pitch)
            if not attack or not (attack[0] > 1.5 or attack[1] > 1.25 or attack[2]):
                continue
        lower = kept[bisect_left(starts, start - 0.15) : bisect_right(starts, start)]
        if match is None and any(
            pitch - p in (19, 24, 28, 31, 34, 36, 38) and level >= 0.55 and end > start + 0.5
            for _, end, p, level, _ in lower
        ):
            continue
        end = _sustain_end(times, active, row, col, len(y) / SR)
        curve = match[4] if match is not None else None
        if match is not None and match[1] > start:
            end = match[1]
        else:
            inferred.add((start, pitch))
        added.append((start, end, pitch, min(0.60, float(onset[row, col]) * 0.65), curve))
    return added


def _picking(y, times, onset, active, events, playable):
    """Locate re-attacks in a run when gain bridges the gaps between strokes."""
    if len(events) < 4 or len(times) < 12:
        return []
    starts = [n[0] for n in events]
    flux = _attack_flux(y, times)
    peaks = np.flatnonzero((flux >= 1.2) & (flux == maximum_filter1d(flux, 7)))
    added = []
    for row in peaks[np.argsort(-flux[peaks])]:
        if row < 5 or row + 6 >= len(times):
            continue
        t = float(times[row])
        nearby = events[bisect_left(starts, t - 0.8) : bisect_right(starts, t + 0.8)]
        if len(nearby) < 4 or any(abs(t - n[0]) < 0.058 for n in nearby + added):
            continue
        strokes = 1 + sum(b[0] - a[0] > 0.055 for a, b in itertools.pairwise(nearby))
        if strokes < 4 or len(nearby) > 1.6 * strokes:
            continue
        # Require one dominant, independently detected pitch. A chord, rake,
        # or moving arpeggio must not turn every flux peak into a re-pluck.
        counts = np.zeros(onset.shape[1], dtype=int)
        for _, _, p, *_ in nearby:
            if 0 <= p - LOW < len(counts):
                counts[p - LOW] += 1
        strength = onset[row - 2 : row + 3].max(0)
        held = active[row : row + 6].mean(0)
        col = int(np.argmax(strength + 0.15 * held + 0.05 * counts.clip(max=3)))
        pitch = LOW + col
        if playable is not None and pitch not in playable:
            continue
        if counts[col] < max(3, 0.45 * strokes) or strength[col] < 0.30 or held[col] < 0.8:
            continue
        end = _sustain_end(times, active, row, col, len(y) / SR)
        added.append((t, end, pitch, min(0.55, float(strength[col]) * 0.7), None))
    return added


def _release_strums(events, inferred, extensions=None):
    """Limit sustain-map bleed across repeated strokes of a distorted chord.

    Only constrain the inferred portion of a sustain. A base detector's
    independent duration can continue through one or more strokes.
    """
    extensions = extensions or {}
    strokes = []
    i = 0
    while i < len(events):
        start = events[i][0]
        j = i + 1
        while j < len(events) and events[j][0] - start <= 0.055:
            j += 1
        if j - i >= 2:
            strokes.append(start)
        i = j
    for i, (start, end, pitch, level, curve) in enumerate(events):
        key = (start, pitch)
        if key not in inferred and key not in extensions:
            continue
        left = bisect_left(strokes, start - 1.6)
        right = bisect_right(strokes, start + 1.6)
        nxt = bisect_right(strokes, start + 0.08)
        if right - left >= 3 and nxt < right and strokes[nxt] < end:
            release = max(strokes[nxt], extensions.get(key, start))
            events[i] = (start, min(end, release), pitch, level, curve)
    return events


def prepare_strums(notes, tuning, capo):
    """Resolve rounding across a series of strokes before the string search.

    Input is time-ordered, freshly decoded audio. Keep media endpoints intact.
    Return soft preferences only when several nearby voices fit open strings.
    """
    strokes = []
    i = 0
    while i < len(notes):
        j = i + 1
        while j < len(notes) and notes[j].start - notes[i].start <= 0.055:
            j += 1
        if 2 <= j - i <= 6:
            strokes.append((notes[i].start, notes[i:j]))
        i = j
    opens = [pitch + capo for pitch in tuning]
    preferences = {}
    for i, (start, group) in enumerate(strokes):
        nearby = [(s, g) for s, g in strokes[max(0, i - 8) : i + 9] if abs(s - start) < 1.6]
        pitches = [note.pitch for _, chord in nearby for note in chord]
        if len(nearby) < 3 or len(pitches) < 8:
            continue
        beat = group[(len(group) - 1) // 2].beat
        # A 55 ms rake can straddle a grid line. Only move a minority of
        # voices by one grid step when at least three form a single stroke.
        if (
            len(group) >= 3
            and sum(n.beat == beat for n in group) > len(group) / 2
            and all(abs(n.beat - beat) <= 0.25 for n in group)
        ):
            for n in group:
                n.beat = beat
        for s, previous in nearby:
            if s >= start - 0.08:
                break
            for n in previous:
                if n.beat < beat < n.beat + n.length and n.end <= start + 0.01:
                    n.length = beat - n.beat
        # Require the same open-string pitches to recur across strokes.
        # A passing melody that happens to touch open notes is insufficient.
        repeated = {
            pitch
            for pitch in opens
            if sum(any(n.pitch == pitch for n in chord) for _, chord in nearby) >= 3
        }
        if (
            len(repeated) >= 3
            and sum(p in repeated for p in pitches) >= 0.5 * len(pitches)
            and min(pitches) <= min(opens) + 12
        ):
            for n in group:
                if n.pitch in repeated:
                    preferences[n.id] = {
                        string: float(n.pitch != pitch) for string, pitch in enumerate(opens, 1)
                    }
    return preferences


def decode(y, times, maps, notes, playable):
    """Decode the specialist map, using nearby base notes for curves and timing."""
    from .transcribe import rapid_notes

    duration = len(y) / SR
    limit = int(np.searchsorted(times, duration))
    if limit < 5:
        return notes
    times = times[:limit]
    onset, active = maps[:, :limit]
    by_pitch = defaultdict(list)
    rapid = rapid_notes(notes, minimum=3, max_overlap=0.05)
    for i, note in enumerate(notes):
        by_pitch[note[2]].append((i, note))

    peaks = onset == maximum_filter1d(onset, 7, axis=0)
    rows, cols = np.nonzero(peaks & (onset >= 0.92))
    kept = []
    inferred = set()
    extensions = {}
    starts = defaultdict(list)
    for idx in np.argsort(-onset[rows, cols]):
        row, col = int(rows[idx]), int(cols[idx])
        start, pitch = float(times[row]), LOW + col
        if playable is not None and pitch not in playable:
            continue
        if row + 4 >= limit or active[row : row + 7, col].mean() < 0.45:
            continue
        match = min(
            (n for _, n in by_pitch[pitch] if abs(n[0] - start) < 0.05),
            key=lambda n: abs(n[0] - start),
            default=None,
        )
        if match is not None:
            start = match[0]
        elif any(
            pitch - lower in (19, 24, 28, 31, 34, 36, 38)
            and level >= 0.55
            and 0 <= start - s < 0.15
            and e > start + 0.5
            for s, e, lower, level, _ in notes
        ):
            continue
        elif onset[row, col] < 0.96 and any(
            col >= step and onset[max(0, row - 4) : row + 5, col - step].max() >= 0.90
            for step in (12, 19, 24, 28, 31, 36)
        ):
            # Intermodulation and odd harmonics can acquire their own peaks
            # through clipping. Require stronger independent evidence here.
            continue
        if any(abs(t - start) < 0.065 for t in starts[pitch]):
            continue
        end = _sustain_end(times, active, row, col, duration)
        starts[pitch].append(start)
        if match is None:
            inferred.add((start, pitch))
            kept.append((start, end, pitch, min(0.64, float(onset[row, col]) * 0.67), None))
        else:
            # Active maps can bleed across quick chord changes. Only extend
            # a short base note for a clearly sustained tone.
            stop = max(match[1], end) if end - start >= 1 else match[1]
            if stop > match[1]:
                extensions[start, pitch] = match[1]
            kept.append((start, stop, pitch, match[3], match[4]))

    # Attacks at the left edge have no preceding context. Preserve the
    # independent detector's first strike, and short, fast picked runs.
    for pitch, events in by_pitch.items():
        col = pitch - LOW
        if not 0 <= col < onset.shape[1]:
            continue
        for index, note in events:
            start, end, _, level, curve = note
            if start >= duration or any(abs(t - start) < 0.065 for t in starts[pitch]):
                continue
            row = int(np.searchsorted(times, start))
            peak = onset[max(0, row - 4) : row + 5, col].max()
            if (start < 0.105 and level >= 0.5 and peak >= 0.55) or (index in rapid and peak >= 0.60):
                starts[pitch].append(start)
                if row + 4 < limit:
                    sustain = _sustain_end(times, active, row, col, duration)
                    if start < 0.105 or sustain - start >= 1:
                        if sustain > end:
                            extensions[start, pitch] = end
                        end = max(end, sustain)
                kept.append((start, end, pitch, level, curve))
    kept = _join_swells(y, times, onset, active, kept)
    recovered = _recover(y, times, onset, active, peaks, kept, playable, by_pitch, inferred)
    if recovered:
        kept = _join_swells(y, times, onset, active, kept + recovered)
    picked = _picking(y, times, onset, active, kept, playable)
    if picked:
        inferred.update((s, p) for s, _, p, *_ in picked)
        kept = clip_repeats(kept + picked)
    return _release_strums(kept, inferred, extensions)
