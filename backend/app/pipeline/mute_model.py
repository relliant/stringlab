"""Per-string dead-note probabilities for a candidate attack, independent of tuning."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.special import expit

SHA256 = "498cc92e24f4b03acfc0048097064cb430bbc923f29537dbaf7b503745cdd6a8"
RATE = 22050
BEFORE = 882
SAMPLES = 4096
# Spectral shape at 21.5 Hz resolution and two measures of temporal decay.
BINS = np.unique(np.rint(np.geomspace(3, 380, 128)).astype(int))
DIM = (len(BINS) - 1) * 3
SHAPES = {"mean": (DIM,), "scale": (DIM,), "w": (DIM, 96), "b": (96,), "out": (96, 7), "bias": (7,)}


def features(clips):
    """Extract the central attack relative to the ringing background and its own tail."""
    frames = np.lib.stride_tricks.sliding_window_view(clips, 882, axis=-1)[..., ::220, :]
    spec = abs(rfft(frames * np.hanning(882).astype("f"), 1024))
    bands = np.add.reduceat(spec, BINS, axis=-1)[..., :-1] / np.diff(BINS).astype("f")
    peak = bands[..., 2:10, :].max(axis=-2)
    floor = np.maximum(peak.max(axis=-1, keepdims=True) * 0.004, 1e-8)
    log = np.log(peak + floor)
    before = np.log(bands[..., :2, :].mean(axis=-2) + floor)
    after = np.log(bands[..., -4:, :].mean(axis=-2) + floor)
    return np.concatenate((log - log.mean(axis=-1, keepdims=True), log - before, log - after), axis=-1)


def load(path: Path | None = None):
    from .. import store

    installed = path is None
    path = path or store.DATA / "weights" / "mute_strings.npz"
    try:
        if not 0 < path.stat().st_size < 250000:
            return None
        buf = path.read_bytes()
        expected = SHA256 if installed else path.with_suffix(".sha256").read_text().strip()
        if hashlib.sha256(buf).hexdigest() != expected:
            return None
        with zipfile.ZipFile(io.BytesIO(buf)) as archive:
            if len(archive.infolist()) != len(SHAPES) or any(
                z.compress_type != zipfile.ZIP_STORED or z.file_size > 200000
                for z in archive.infolist()
            ):
                return None
        with np.load(io.BytesIO(buf), allow_pickle=False) as data:
            result = {k: data[k] for k in SHAPES}
        for k, v in result.items():
            if (
                v.shape != SHAPES[k]
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                or abs(v).max() > 100
            ):
                return None
        return result if result["scale"].min() >= 0.01 else None
    except (OSError, ValueError, TypeError, KeyError, EOFError, RuntimeError, zipfile.BadZipFile):
        return None


def predict(model, clips):
    x = np.clip((features(clips) - model["mean"]) / model["scale"], -2.8, 2.8)
    hidden = np.maximum(x @ model["w"] + model["b"], 0)
    # First six outputs are independent, last output is presence of any X.
    return expit(hidden @ model["out"] + model["bias"])
