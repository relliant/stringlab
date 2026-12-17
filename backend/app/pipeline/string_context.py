"""Estimate string probabilities from neighboring attacks and their partials."""

from functools import lru_cache

import numpy as np

from .. import store
from ..domain.score import STANDARD
from . import polyphonic

NAME = "string_context.onnx"
WIDTH = 85 + 49 + 6 + 8


def features(rows):
    """One vector per attack, ordered low to high within each strum."""
    ordered = []
    i = 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and rows[j][0].start - rows[i][0].start <= 0.055:
            j += 1
        ordered.extend(sorted(rows[i:j], key=lambda row: row[0].pitch))
        i = j
    notes, vectors = zip(*ordered)
    pitch = np.array([n.pitch for n in notes])
    times = np.array([n.start for n in notes])
    dt = np.diff(times).clip(0, 1)
    interval = np.diff(pitch).clip(-24, 24) / 12
    context = np.column_stack(
        [
            np.r_[1, dt],
            np.r_[dt, 1],
            np.r_[0, interval],
            np.r_[interval, 0],
            np.r_[False, dt < 0.06],
            np.r_[dt < 0.06, False],
            np.minimum([n.end - n.start for n in notes], 1),
            np.isin(pitch, STANDARD),
        ]
    )
    fret = pitch[:, None] - STANDARD
    x = np.column_stack([np.stack(vectors), np.eye(49)[pitch - 40], fret.clip(-1, 25), context])
    return notes, x.astype(np.float32)


def predict(model, x):
    (logits,) = model.run(["logits"], {"attacks": x[None]})
    if (
        not isinstance(logits, np.ndarray)
        or logits.shape != (1, len(x), 6)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("琴弦上下文模型输出无效")
    fret = x[:, :1] - STANDARD
    values = np.where((fret >= 0) & (fret <= 24), logits[0], -np.inf)
    weights = np.exp(values - values.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


@lru_cache(maxsize=1)
def _session(data):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
    (source,) = session.get_inputs()
    (dest,) = session.get_outputs()
    if (
        (source.name, dest.name) != ("attacks", "logits")
        or source.shape != [1, "notes", WIDTH]
        or dest.shape != [1, "notes", 6]
        or source.type != "tensor(float)"
        or dest.type != "tensor(float)"
    ):
        return None
    probe = np.zeros((8, WIDTH), dtype=np.float32)
    probe[:, 0] = np.arange(60, 68)
    predict(session, probe)
    return session


def load(path=None):
    try:
        with (path or store.DATA / "weights" / NAME).open("rb") as handle:
            data = handle.read(2**20 + 1)
        if 0 < len(data) <= 2**20:
            return _session(data)
    except (OSError, ValueError, TypeError, RuntimeError, *polyphonic.ort_errors()):
        pass
    return None
