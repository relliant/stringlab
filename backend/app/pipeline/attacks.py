"""Validate individual plucks independently of the minimum sustained-note length."""

from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
from scipy.ndimage import maximum_filter1d

_SR = 22050
_HOP = 256
_WIDTH = 4 * _HOP


@lru_cache(maxsize=64)
def _kernel(pitch):
    frequency = 440 * 2 ** ((pitch - 69) / 12)
    phase = -2j * np.pi * frequency * np.arange(_WIDTH) / _SR
    return (np.hanning(_WIDTH) * np.exp(np.arange(1, 6)[:, None] * phase)).astype(np.complex64)


def _harmonics(y, starts, pitches):
    # Four short windows straddle each onset. Compare levels within the same
    # partial as well as against full-band RMS, including under compression.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 8 * _HOP), _WIDTH)
    offsets = np.array([-6, -3, 0, 3]) * _HOP
    amplitude = np.zeros((len(starts), 4, 5), np.float32)
    rms = np.zeros((len(starts), 4), np.float32)
    for pitch in np.unique(pitches):
        ix = np.flatnonzero(pitches == pitch)
        windows = frames[np.rint(starts[ix, None] * _SR).astype(int) + 8 * _HOP + offsets]
        amplitude[ix] = np.abs(np.einsum("ijk,hk->ijh", windows, _kernel(int(pitch)))) / _WIDTH
        rms[ix] = np.sqrt(np.mean(windows**2, axis=2))
    peaks = amplitude[:, 2:].max(axis=1)
    relative = peaks / np.maximum(rms[:, 2:].max(axis=1, keepdims=True), 1e-7)
    growth = np.log((peaks + 1e-7) / (amplitude[:, :2].min(axis=1) + 1e-7)).clip(-4, 4)
    return [
        relative,
        growth,
        np.log((rms[:, 2:].max(axis=1) + 1e-7) / (rms[:, :2].min(axis=1) + 1e-7)).clip(-4, 4),
    ]


def candidates(y, output, times, offset):
    """Features shared by training and inference. Time in seconds, pitch in MIDI."""
    onsets, frames, contour = output["onset"], output["note"], output["contour"]
    local = maximum_filter1d(onsets, 7, axis=0)
    peaks = (local == onsets) & (onsets >= 0.26)
    rows, cols = np.nonzero(peaks)
    valid = (cols + offset >= 35) & (cols + offset <= 88) & (times[rows] < len(y) / _SR)
    rows, cols = rows[valid], cols[valid]
    fine = maximum_filter1d(contour, 3, axis=1)[:, ::3]
    near = (rows[:, None] + np.arange(-1, 7)).clip(0, len(frames) - 1)
    valid = (frames[near, cols[:, None]].max(axis=1) >= 0.14) | (
        fine[near, cols[:, None]].max(axis=1) >= 0.15
    )
    rows, cols = rows[valid], cols[valid]
    if not len(rows):
        return rows, cols, None
    index = (rows[:, None] + np.arange(-8, 13)).clip(0, len(frames) - 1)
    f = frames[index, cols[:, None]]
    c = fine[index, cols[:, None]]
    o = onsets[index, cols[:, None]]
    x = [cols, o[:, 8], o[:, 6:11].mean(axis=1), o[:, :5].max(axis=1), o[:, 12:].max(axis=1)]
    for band in (f, c):
        x.extend(
            [
                band[:, :7].max(axis=1),
                band[:, 4:9].min(axis=1),
                band[:, 8],
                band[:, 8:15].max(axis=1),
                band[:, 8:15].mean(axis=1),
                band[:, 15:].mean(axis=1),
            ]
        )
    # Nearby fundamentals and harmonics can account for apparent weak notes.
    for delta in (-19, -12, -1, 1, 12, 19):
        col = cols + delta
        valid = (col >= 0) & (col < frames.shape[1])
        col = col.clip(0, frames.shape[1] - 1)
        x.extend([frames[index[:, 7:15], col[:, None]].max(axis=1) * valid, local[rows, col] * valid])
    x.extend([local[rows].max(axis=1), (local[rows] > 0.55).sum(axis=1), frames[rows].max(axis=1)])
    x.extend(_harmonics(y, times[rows], cols + offset))
    return rows, cols, np.column_stack(x).astype(np.float32)


_MODEL_SHAPES = {"mean": (43,), "std": (43,), "w1": (43, 48), "b1": (48,), "w2": (48, 1), "b2": (1,)}


def load(path: Path | None = None):
    from .. import store

    try:
        with np.load(path or store.DATA / "weights" / "attacks.npz", allow_pickle=False) as data:
            if data["version"].item() != 1:
                return None
            model = {key: data[key] for key in _MODEL_SHAPES}
            for key, shape in _MODEL_SHAPES.items():
                a = model[key]
                if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                    return None
            if np.any(model["std"] <= 0):
                return None
            return model
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile, ZlibError):
        return None


def predict(x, model):
    z = ((x - model["mean"]) / model["std"]).clip(-5, 5)
    h = np.maximum(z @ model["w1"] + model["b1"], 0)
    logits = (h @ model["w2"] + model["b2"])[:, 0]
    return 1 / (1 + np.exp(-logits.clip(-30, 30)))


def steady_sustain(y, start):
    """Check for the flat envelope of a compressed sustain across a proposed split."""
    center = round(start * _SR)
    hop = round(0.02 * _SR)
    if center < 5 * hop or center + 5 * hop > len(y):
        return False
    segment = y[center - 5 * hop : center + 5 * hop]
    rms = np.sqrt(np.mean(segment.reshape(10, hop) ** 2, axis=1))
    # A brief mute or a transient in any 20 ms bin protects a real re-pluck.
    return bool(
        rms.min() > 1e-5 and rms.max() < 1.2 * rms.min() and np.max(abs(segment)) < 1.85 * rms.mean()
    )


def refine(y, output, times, offset, notes, model, threshold=0.55, reject=0.2):
    from .transcribe import _attack

    rows, cols, x = candidates(y, output, times, offset)
    if x is None:
        return notes
    probabilities = predict(x, model)
    by_pitch = {}
    for idx, col in enumerate(cols):
        by_pitch.setdefault(int(col + offset), []).append(idx)
    kept = []
    starts = times[rows]
    # Keep timing and bend information from the sustained-note decoder.
    # Only suppress weak events when the nearest onset independently fails.
    for note in notes:
        start, _end, pitch, level, _ = note
        nearby = [i for i in by_pitch.get(pitch, []) if abs(starts[i] - start) <= 0.04]
        if nearby and max(probabilities[nearby]) < reject and level < 0.55:
            evidence = _attack(y, start, pitch)
            if not evidence or min(evidence[:2]) < 2.2:
                continue
        kept.append(note)
    occupied = {}
    for start, _, pitch, *_ in kept:
        occupied.setdefault(pitch, []).append(start)
    # A sequence of distinct pitches with strong, isolated attacks can have
    # very little sustained energy. Never let inferred notes support each other.
    support = (probabilities >= 0.24) & (output["onset"][rows, cols] >= 0.5)
    for i in np.argsort(-probabilities):
        if probabilities[i] < 0.24:
            break
        start = float(starts[i])
        col = int(cols[i])
        pitch = col + offset
        existing = occupied.setdefault(pitch, [])
        if any(abs(t - start) < 0.065 for t in existing):
            continue
        # A strong lower note can explain high partials of the same attack.
        if probabilities[i] < 0.85 and any(
            abs(s - start) < 0.04 and pitch - p in (19, 24, 28, 31, 34, 36, 38) and level > 0.55
            for s, _, p, level, _ in notes
        ):
            continue
        evidence = _attack(y, start, pitch)
        if not evidence:
            continue
        fundamental, combined, reset = evidence
        # Another string can trigger onset salience on a ringing string.
        if (
            not reset
            and min(fundamental, combined) < 1.65
            and any(p == pitch and s < start < e + 0.05 for s, e, p, *_ in notes)
        ):
            continue
        if probabilities[i] < threshold:
            if min(fundamental, combined) < 2 or not support[i]:
                continue
            dt = abs(starts - start)
            if np.any(support & (dt < 0.04) & (cols != col)):
                continue
            if not np.any(support & (dt >= 0.065) & (dt < 0.16) & (abs(cols - col) <= 5)):
                continue
        # Stop when the activation decays or after a short fallback window.
        a = int(rows[i])
        b = min(a + 4, len(times) - 1)
        while b < min(a + 21, len(times) - 1) and output["note"][b, col] >= 0.25:
            b += 1
        if times[b] - start < 0.03:
            continue
        existing.append(start)
        kept.append((start, float(times[b]), pitch, min(0.64, float(probabilities[i]) * 0.72), None))
    return clip_repeats(kept)


def clip_repeats(kept):
    # A recovered pluck can be inside a single sustained prediction. Releasing
    # at the next attack prevents double reservation and preserves media time.
    next_attack = {}
    kept.sort(key=lambda event: (event[0], event[2]))
    for i in reversed(range(len(kept))):
        s, e, p, a, bends = kept[i]
        if p in next_attack and e > next_attack[p] > s:
            kept[i] = (s, next_attack[p], p, a, bends)
        next_attack[p] = s
    return kept
