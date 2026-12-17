"""Guitar string likelihoods from harmonic envelopes. No training framework at runtime."""

from itertools import islice
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from .. import store
from ..domain.score import STANDARD, Score

_MODEL_ERRORS = (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError, ZlibError)
SR = 22050
_PARTIALS = 12
_SIZE = 2048
_FFT = 8192
_WINDOW = np.hanning(_SIZE).astype(np.float32)
_OFFSETS = np.array([0, 1102, 2425])
_WIDTH = 1 + 7 * _PARTIALS


def features(samples: np.ndarray, pitch: int) -> np.ndarray | None:
    """Measure 12 partials at the attack and twice during the early decay."""
    if len(samples) < _SIZE or not 40 <= pitch <= 88:
        return None
    samples = np.pad(samples, (0, max(0, _SIZE + _OFFSETS[-1] - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(samples, _SIZE)[_OFFSETS]
    spectrum = np.abs(rfft(windows * _WINDOW, n=_FFT, axis=1))
    if spectrum[0].max() < 1e-4:
        return None
    fundamental = 440 * 2 ** ((pitch - 69) / 12)
    centers = fundamental * np.arange(1, _PARTIALS + 1) * _FFT / SR
    # Permit modest detuning and increasing inharmonicity of higher partials.
    offsets = np.arange(-18, 19)
    bins = np.rint(centers[:, None]).astype(int) + offsets
    radius = np.minimum(fundamental * 0.32 * _FFT / SR, 3 + 0.025 * centers)
    valid = (abs(offsets) <= radius[:, None]) & (bins < spectrum.shape[1]) & (bins >= 0)
    bands = spectrum[:, bins.clip(0, spectrum.shape[1] - 1)] * valid
    peaks = bands.max(axis=2)
    floor = spectrum.max() * 1e-4
    level = np.log(peaks + floor)
    relative = level - np.log(np.maximum(peaks.max(axis=1, keepdims=True), floor))
    decay = (level[1:] - level[0]).clip(-5, 5)
    # Spectral peak location and local concentration complement relative levels.
    peak_bin = np.rint(centers) + offsets[bands[0].argmax(axis=1)]
    detune = np.clip((peak_bin / centers - 1) * 100, -3, 3)
    concentration = peaks[0] / (bands[0].sum(axis=1) + floor)
    return np.concatenate(([pitch], relative.ravel(), decay.ravel(), detune, concentration)).astype(
        np.float32
    )


def extract(path: Path, notes):
    """Use the same resampling and onset-relative windows for training and inference."""
    from .transcribe import _read_segment

    with sf.SoundFile(path) as handle:
        for note in sorted(notes, key=lambda n: n.start):
            if note.locked or note.source == "manual" or note.end - note.start < 0.07:
                continue
            if not 40 <= note.pitch <= 88:
                continue
            y = _read_segment(handle, note.start, note.start + 0.205, SR)
            vector = features(y, note.pitch)
            if vector is not None:
                yield note, vector


def load(path: Path | None = None):
    with np.load(path or store.DATA / "weights" / "strings.npz", allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("不兼容的弦品模型")
        arrays = tuple(data[key] for key in ("mean", "std", "w1", "b1", "w2", "b2"))
    mean, std, w1, b1, w2, b2 = arrays
    if (
        mean.shape != (_WIDTH,)
        or std.shape != mean.shape
        or np.any(std <= 0)
        or w1.shape != (_WIDTH, 64)
        or b1.shape != (64,)
        or w2.shape != (64, 6)
        or b2.shape != (6,)
        or not all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError("弦品模型参数无效")
    return arrays


def available() -> bool:
    try:
        load()
    except _MODEL_ERRORS:
        return False
    return True


def predict(x, model):
    mean, std, w1, b1, w2, b2 = model
    hidden = np.maximum(0, ((x - mean) / std).clip(-5, 5) @ w1 + b1)
    logits = hidden @ w2 + b2
    # Only the strings that can play this pitch compete for probability mass.
    fret = x[:, :1] - np.array(STANDARD)
    logits[(fret < 0) | (fret > 24)] = -np.inf
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    return probs / probs.sum(axis=1, keepdims=True)


def score_strings(score: Score, path: Path) -> None:
    if not score.notes:
        return
    if score.tuning != STANDARD or score.capo:
        score.warnings.append("弦品模型仅适用于标准调弦和无变调夹，本次按可弹位置推断。")
        return
    try:
        model = load()
    except _MODEL_ERRORS:
        score.warnings.append("弦品模型未加载，本次按可弹位置推断。")
        return

    from . import polyphonic, string_context

    context = string_context.load()
    rows = extract(path, (n for n in score.notes if n.source == "audio"))
    # Both temporal convolutions need four neighbors. Include extra rows so
    # a strum split across two batches can still be sorted as one chord.
    previous = []
    pending = list(islice(rows, 268))
    while pending:
        batch, future = pending[:256], pending[256:]
        notes, vectors = zip(*batch)
        scores = predict(np.stack(vectors), model)
        window = previous + pending
        if context is not None and len(window) >= 4:
            try:
                ordered, x = string_context.features(window)
                lookup = {n.id: p for n, p in zip(ordered, string_context.predict(context, x))}
                scores = 0.15 * scores + 0.85 * np.stack([lookup[n.id] for n in notes])
            except (ValueError, TypeError, RuntimeError, *polyphonic.ort_errors()):
                context = None
                score.warnings.append("琴弦上下文模型运行异常，从本段起使用单音音色模型。")
        for note, probabilities in zip(notes, scores):
            note.string_scores = [round(float(p), 5) for p in probabilities]
        previous = batch[-12:]
        pending = future + list(islice(rows, 268 - len(future)))
