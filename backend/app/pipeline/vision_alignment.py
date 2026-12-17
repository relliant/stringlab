"""Estimate the time mapping between a video's audio and the main audio."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d
from scipy.stats import theilslopes

_SAMPLE_RATE = 11025
_HOP = 110
_FRAME_RATE = _SAMPLE_RATE / _HOP
_MIN_OVERLAP = 5.0


def _onsets(path: Path) -> np.ndarray:
    """Decode to mono and extract a positive spectral-flux envelope."""
    parts: list[np.ndarray] = []
    pending = np.empty(0, dtype=np.float32)
    previous = None
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        divisor = gcd(rate, _SAMPLE_RATE)
        # Whole-second blocks keep resampling phases aligned across boundaries.
        while True:
            block = source.read(rate * 30, dtype="float32", always_2d=True)
            if not len(block):
                break
            audio = block.mean(axis=1)
            if not np.isfinite(audio).all():
                raise ValueError(f"Non-finite audio samples: {path}")
            if rate != _SAMPLE_RATE:
                audio = signal.resample_poly(audio, _SAMPLE_RATE // divisor, rate // divisor)
            audio = np.concatenate((pending, audio))
            if len(audio) < 1024:
                pending = audio
                continue
            _, _, spectrum = signal.stft(
                audio,
                fs=_SAMPLE_RATE,
                nperseg=1024,
                noverlap=1024 - _HOP,
                boundary=None,
                padded=False,
            )
            pending = audio[spectrum.shape[1] * _HOP :]
            # Preserve the previous frame to calculate flux across block boundaries.
            spectrum = np.log1p(1000 * np.abs(spectrum))
            if previous is not None:
                spectrum = np.concatenate((previous, spectrum), axis=1)
            previous = spectrum[:, -1:]
            parts.append(np.maximum(np.diff(spectrum, axis=1), 0).mean(axis=0))
    if not parts:
        return np.empty(0)
    flux = np.concatenate(parts)
    if not len(flux):
        return flux
    # Remove the slow energy envelope while preserving attacks.
    smooth = uniform_filter1d(flux, size=101, mode="reflect")
    return flux - smooth


def _match(
    video: np.ndarray, main: np.ndarray, min_overlap: int, lag_range: tuple[int, int] | None = None
) -> tuple[float, float] | None:
    """Return (lag in frames, correlation), rejecting weak or ambiguous peaks."""
    if min(len(video), len(main)) < min_overlap:
        return None
    corr = signal.correlate(video, main, mode="full", method="fft")
    lags = signal.correlation_lags(len(video), len(main), mode="full")
    # Compute local Pearson correlations for the actual overlap at each lag.
    starts_v = np.maximum(lags, 0)
    starts_m = np.maximum(-lags, 0)
    lengths = np.minimum(len(video) - starts_v, len(main) - starts_m)
    valid = lengths >= min_overlap
    if lag_range is not None:
        valid &= (lags >= lag_range[0]) & (lags <= lag_range[1])
    if not valid.any():
        return None

    def sums(x: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cumulative = np.r_[0.0, np.cumsum(x, dtype=np.float64)]
        squares = np.r_[0.0, np.cumsum(x * x, dtype=np.float64)]
        return (
            cumulative[starts + lengths] - cumulative[starts],
            squares[starts + lengths] - squares[starts],
        )

    sum_v, sq_v = sums(video, starts_v)
    sum_m, sq_m = sums(main, starts_m)
    denom = np.sqrt(np.maximum(sq_v - sum_v**2 / lengths, 0) * np.maximum(sq_m - sum_m**2 / lengths, 0))
    scores = np.full(len(lags), -1.0)
    usable = valid & (denom > 1e-12)
    scores[usable] = (corr[usable] - sum_v[usable] * sum_m[usable] / lengths[usable]) / denom[usable]
    peak = int(np.argmax(scores))
    best = float(scores[peak])
    if best < 0.25:
        return None
    # A repeated beat or repeated passage can create convincing but wrong peaks.
    alternative = scores.copy()
    alternative[max(0, peak - int(_FRAME_RATE * 0.3)) : peak + int(_FRAME_RATE * 0.3) + 1] = -1
    separation = best - float(np.max(alternative))
    if separation < 0.04:
        return None
    confidence = np.clip((best - 0.2) / 0.6, 0, 1) * min(1.0, separation / 0.15)
    return float(lags[peak]), float(confidence)


def align(video_audio: Path, main_audio: Path) -> tuple[float, float]:
    """Return (video time minus main audio time in seconds, confidence in [0, 1]).

    The offset refers to main audio time zero when drift can be estimated.
    Confidence is reduced when drift makes a constant offset unreliable, or
    when there is insufficient evidence to assess drift. Silence, unrelated
    audio and ambiguous matches return (0.0, 0.0). Confidence is a heuristic,
    not a calibrated probability. File decoding errors propagate to the caller.
    """
    video = _onsets(video_audio)
    main = _onsets(main_audio)
    match = _match(video, main, int(_MIN_OVERLAP * _FRAME_RATE))
    if match is None:
        # Drift can smear the full-length peak. Locate a shorter central anchor.
        anchor_size = int(12 * _FRAME_RATE)
        if len(main) < anchor_size:
            return 0.0, 0.0
        anchor_start = (len(main) - anchor_size) // 2
        match = _match(video, main[anchor_start : anchor_start + anchor_size], int(10 * _FRAME_RATE))
        if match is None:
            return 0.0, 0.0
        lag = match[0] - anchor_start
        confidence = min(match[1], 0.4)
    else:
        lag, confidence = match
    offset = lag / _FRAME_RATE

    # Find independent local matches near the global alignment. A linear fit
    # estimates clock drift; widely separated windows make it observable.
    window = int(12 * _FRAME_RATE)
    if len(main) < window * 3:
        return offset, min(confidence, 0.7)
    points: list[tuple[float, float]] = []
    for start in np.linspace(0, len(main) - window, 9, dtype=int):
        expected = start + round(lag)
        margin = int(2 * _FRAME_RATE)
        left = max(0, expected - margin)
        right = min(len(video), expected + window + margin)
        local = _match(video[left:right], main[start : start + window], int(8 * _FRAME_RATE))
        if local is not None:
            local_lag, _ = local
            points.append(
                ((start + window / 2) / _FRAME_RATE, (left + local_lag - start) / _FRAME_RATE)
            )
    if len(points) < 3:
        return offset, min(confidence, 0.4)
    times, offsets = np.array(points).T
    if np.ptp(times) < 24:
        return offset, min(confidence, 0.4)
    slope, intercept, _, _ = theilslopes(offsets, times)
    residuals = np.abs(offsets - (intercept + slope * times))
    inliers = residuals < 0.08
    if (
        inliers.sum() < 3
        or inliers.sum() < len(points) * 0.7
        or np.ptp(times[inliers]) < 24
        or abs(slope) > 0.02
    ):
        return offset, min(confidence, 0.3)
    slope, intercept = np.polyfit(times[inliers], offsets[inliers], 1)
    drift_span = abs(slope) * np.ptp(times[inliers])
    confidence *= float(inliers.mean())
    if drift_span < 0.02:
        return offset, confidence
    # As drift grows, no single offset can represent the entire recording.
    confidence *= float(np.exp(-drift_span / 0.1))
    return float(intercept), confidence
