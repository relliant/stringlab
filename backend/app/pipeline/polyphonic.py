"""Dense, guitar-specific onset and sustain maps. No candidate threshold at input."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .attacks import clip_repeats

SR = 22050
LOW = 35
PITCHES = np.arange(LOW, 89)
CHANNELS = 22
NAME = "polyphonic.onnx"


def features(y, output, times, offset):
    """Channels × time × MIDI pitch. Use the network's actual, drift-corrected times."""
    if not len(times):
        return np.empty((CHANNELS, 0, len(PITCHES)), np.float32)
    cols = PITCHES - offset
    centers = np.rint(times * SR).astype(int)
    notes = output["note"]
    onsets = output["onset"]
    contour = maximum_filter1d(output["contour"], 3, axis=1)[:, ::3]
    shape = (len(times), len(cols))
    channels = [notes[:, cols], onsets[:, cols], contour[:, cols]]
    for delta in (-19, -12, 12):
        other = cols + delta
        channels.append(notes[:, other.clip(0, notes.shape[1] - 1)] * (other >= 0))
    channels.extend(
        [
            np.broadcast_to((PITCHES - 60) / 24, shape),
            np.broadcast_to(onsets.max(axis=1, keepdims=True), shape),
        ]
    )
    # Long windows resolve harmonics of the bass strings, short ones resolve
    # individual attacks. Keep subharmonics too, to disambiguate octaves.
    hz = 440 * 2 ** ((PITCHES - 69) / 12)
    bins = np.rint(hz[None, :] * np.array([0.5, 1, 2, 3, 4, 5])[:, None] * 4096 / SR).astype(int)
    for size in (2048, 768):
        padded = np.pad(y, (size // 2, size // 2 + max(0, int(centers[-1]) - len(y))))
        frames = np.lib.stride_tricks.sliding_window_view(padded, size)[centers]
        window = np.hanning(size).astype(np.float32)
        spectrum = abs(rfft(frames * window, n=4096, axis=1))
        rms = np.sqrt(np.mean(frames**2, axis=1)).clip(min=1e-6)
        energy = spectrum[:, bins] / (size * rms[:, None, None])
        channels.extend(np.log1p(200 * energy).transpose(1, 0, 2))
        channels.append(np.broadcast_to(np.log(rms[:, None] / rms.max()).clip(-6, 0), shape))
    return np.ascontiguousarray(np.stack(channels), dtype=np.float32)


def load(path: Path | None = None):
    from .. import store

    path = path or store.DATA / "weights" / NAME
    try:
        with path.open("rb") as handle:
            data = handle.read(2**20 + 1)
        if 0 < len(data) <= 2**20:
            return _session(data)
    except OSError:
        pass
    return None


@lru_cache(maxsize=2)
def _session(data):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    try:
        session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
        (source,) = session.get_inputs()
        (dest,) = session.get_outputs()
        if (source.name, dest.name) != ("guitar_v1", "maps"):
            return None
        if source.shape != [1, CHANNELS, "time", len(PITCHES)] or dest.shape != [
            1,
            2,
            "time",
            len(PITCHES),
        ]:
            return None
        if source.type != "tensor(float)" or dest.type != "tensor(float)":
            return None
        _run(session, np.zeros((CHANNELS, 32, len(PITCHES)), np.float32))
        return session
    except (ValueError, RuntimeError, *ort_errors()):
        return None


def ort_errors():
    # ORT native exceptions don't share a specific base class.
    from onnxruntime.capi import onnxruntime_pybind11_state as state

    return tuple(
        cls for cls in vars(state).values() if isinstance(cls, type) and issubclass(cls, Exception)
    )


class PredictionError(ValueError):
    pass


def _run(model, x):
    try:
        (maps,) = model.run(["maps"], {"guitar_v1": x[None]})
    except (ValueError, RuntimeError, TypeError, *ort_errors()) as exc:
        raise PredictionError("多音转录模型运行失败") from exc
    if (
        not isinstance(maps, np.ndarray)
        or maps.shape != (1, 2, x.shape[1], len(PITCHES))
        or maps.dtype != np.float32
        or not np.isfinite(maps).all()
        or maps.min() < 0
        or maps.max() > 1
        or any(channel.min() == channel.max() for channel in maps[0])
    ):
        raise PredictionError("多音转录模型输出无效")
    return maps[0]


def predict(y, output, times, offset, model):
    return _run(model, features(y, output, times, offset))


def fuse(y, times, maps, notes, *, playable=None, threshold=0.93, reject=0.85):
    """Review uncertain attacks, then decode independent peaks on all 54 pitches."""
    from .transcribe import _attack, rapid_notes

    duration = len(y) / SR
    limit = int(np.searchsorted(times, duration))
    if limit < 4 or np.max(np.abs(y), initial=0) < 1e-5:
        return notes
    onset, active = maps[:, :limit]
    times = times[:limit]
    kept, occupied = [], {}
    # Brief picked notes often have low sustain scores even when the initial
    # decoder already found an entire distinct melodic run.
    rapid = rapid_notes(notes, minimum=3, max_overlap=0.05)
    for index, note in enumerate(notes):
        s, _, pitch, level, _ = note
        col = pitch - LOW
        if (
            index not in rapid
            and 0 <= col < len(PITCHES)
            and level < 0.55
            and 0.05 < s < duration - 0.10
        ):
            row = int(np.searchsorted(times, s))
            attack = onset[max(0, row - 4) : row + 5, col].max()
            if row < limit and attack < reject and active[row : row + 8, col].mean() < 0.75:
                continue
        kept.append(note)
        occupied.setdefault(pitch, []).append(s)

    # A nearby independently decoded occurrence of the same pitch allows a
    # weaker peak, provided it also passes the physical re-attack check.
    peaks = (onset >= threshold - 0.03) & (onset == maximum_filter1d(onset, 7, axis=0))
    rows, cols = np.nonzero(peaks)
    for idx in np.argsort(-onset[rows, cols]):
        row, col = int(rows[idx]), int(cols[idx])
        pitch, start = col + LOW, float(times[row])
        if playable is not None and pitch not in playable:
            continue
        starts = occupied.setdefault(pitch, [])
        if row + 4 >= limit or any(abs(t - start) < 0.065 for t in starts):
            continue
        if active[row : row + 7, col].mean() < 0.60:
            continue
        prob = float(onset[row, col])
        # Without both sides of the attack window, require a very strong
        # peak or an independently detected chord at that time.
        if (
            (start < 0.105 or duration - start < 0.09)
            and prob < 0.97
            and not any(abs(s - start) < 0.04 for s, *_ in notes)
        ):
            continue
        # The attack transient of an already ringing long note can produce a
        # second peak and phase change, especially on compressed bass strings.
        if prob < threshold and not any(
            p == pitch and abs(s - start) <= 0.4 and not (s < start < e and e - s >= 1)
            for s, e, p, *_ in notes
        ):
            continue
        if prob < threshold or any(p == pitch and s < start < e + 0.05 for s, e, p, *_ in notes):
            evidence = _attack(y, start, pitch)
            if not evidence or (not evidence[2] and min(evidence[:2]) < 1.65):
                continue
        if prob < 0.97 and any(
            abs(s - start) < 0.04 and pitch - p in (19, 24, 28, 31, 34, 36, 38) and level > 0.55
            for s, _, p, level, _ in notes
        ):
            continue
        # End after three consecutive inactive frames. The next real pluck
        # can shorten this interval, never the confidence or bend curve.
        end = row + 4
        while end < limit and active[end : end + 3, col].max() >= 0.5:
            end += 1
        starts.append(start)
        kept.append(
            (start, float(times[end]) if end < limit else duration, pitch, min(0.64, prob * 0.67), None)
        )
    return clip_repeats(kept)
