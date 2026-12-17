"""Estimate a long, tapered fingerboard even with a hidden nut or occluded frets."""

import cv2
import numpy as np


def _axes(gray):
    # Votes from transverse wires accumulate along the neck. Project their
    # centres and look for a long row of roughly perpendicular segments.
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    segments = lines.reshape(-1, 2, 2)
    d = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(d, axis=1)
    size = max(gray.shape)
    use = (lengths > size * 0.019) & (lengths < size * 0.13)
    segments, d = segments[use], d[use]
    angles = np.rad2deg(np.arctan2(d[:, 1], d[:, 0])) % 180
    choices = []
    for angle in range(-90, 90, 2):
        selected = abs(angles - angle - 90) < 11
        if selected.sum() < 16:
            continue
        cs, sn = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        axis = np.array([[cs, -sn], [sn, cs]])
        loc = segments[selected] @ axis
        mid = loc.mean(axis=1)
        ys = mid[:, 1]
        half = size * 0.021
        centers, counts = np.unique(np.rint(ys / (half * 0.5)), return_counts=True)
        for center in centers[np.argsort(-counts)[:2]] * half * 0.5:
            group = abs(ys - center) < half
            if group.sum() < 16 or np.ptp(mid[group, 0]) < 0.36 * size:
                continue
            choices.append((group.sum(), angle, center, axis, loc[group]))
    used = []
    for _, angle, center, axis, loc in sorted(choices, key=lambda x: -x[0]):
        if any(abs(angle - a) <= 6 for a in used):
            continue
        yield center, axis, loc
        used.append(angle)
        if len(used) == 4:
            break


def _fit(centers, size):
    # A perspective projection of a line is fractional linear. Estimate the
    # two endpoints and perspective coefficient from the visible fret wires.
    x = np.sort(centers)
    clusters = np.split(x, np.where(np.diff(x) > size * 0.005)[0] + 1)
    wires = np.array([np.mean(g) for g in clusters])
    if not 15 <= len(wires) <= 60:
        return None
    v = 2 * (1 - 2 ** (-np.arange(25) / 12))
    best = None
    skew = np.linspace(-0.18, 0.18, 25)[:, None]
    mapped = v * (1 + skew) / (1 + skew * v)
    for start in range(min(7, len(wires) - 14)):
        left = wires[start]
        ds = wires[start + 1 :] - left
        ds = ds[(ds > size * 0.25) & (ds < size * 0.65)]
        if not len(ds):
            continue
        projected = left + ds[:, None, None] * (mapped - mapped[:, 1:2]) / (1 - mapped[:, 1:2])
        ix = np.searchsorted(wires, projected).clip(1, len(wires) - 1)
        gap = np.minimum(abs(wires[ix] - projected), abs(wires[ix - 1] - projected))
        spacing = np.diff(projected, axis=-1)
        quality = np.maximum(0, 1 - (gap[:, :, 1:] / np.maximum(size * 0.004, 0.22 * spacing)) ** 2)
        score = quality.sum(axis=-1) + 0.5 * quality[:, :, :6].sum(axis=-1)
        if start:
            # An equally spaced predecessor makes this an interior fret.
            previous = left - wires[start - 1]
            score -= 4 * (abs(previous / spacing[:, :, 0] - 1) < 0.15)
        i, j = np.unravel_index(score.argmax(), score.shape)
        hits = quality[i, j] > 0.2
        if hits.sum() < 15 or hits[:7].sum() < 5 or hits[12:].sum() < 5:
            continue
        if best is None or score[i, j] > best[0]:
            best = (score[i, j], projected[i, j])
    return best


def _strings(gray, axis, row, wires):
    # Sum local line contrast along candidate string trajectories. Search
    # widths independently at the two ends to accommodate taper and perspective.
    nut, end = wires[0], wires[12]
    length = end - nut
    pad = int(length * 0.12)
    height = 2 * pad + 1
    x = np.linspace(nut, end, 400, dtype=np.float32)
    y = np.arange(-pad, pad + 1, dtype=np.float32) + row
    mx = x[None, :] * axis[0, 0] + y[:, None] * axis[0, 1]
    my = x[None, :] * axis[1, 0] + y[:, None] * axis[1, 1]
    strip = cv2.remap(gray, mx.astype("f"), my.astype("f"), cv2.INTER_LINEAR, borderValue=127).astype(
        "f"
    )
    radius = max(2, round(length * 0.005))
    ridge = strip - 0.5 * (np.roll(strip, radius, axis=0) + np.roll(strip, -radius, axis=0))
    # Interpolate both ends of a line in the rectified strip. Restrict slopes
    # before the six-string fit to avoid tracing frets or background edges.
    step = max(4, round(0.08 * length))
    left, right = np.where(abs(np.subtract.outer(np.arange(height), np.arange(height))) <= step)
    t = np.linspace(0, 1, len(x), dtype="f")
    strength = np.zeros((height, height))
    # Keep remap below OpenCV's signed 16-bit dimension limit on close-ups.
    for i in range(0, len(left), 4096):
        lo, hi = left[i : i + 4096], right[i : i + 4096]
        coords = lo[:, None] + (hi - lo)[:, None] * t
        contrast = cv2.remap(
            ridge,
            np.broadcast_to(np.arange(len(x), dtype="f"), coords.shape),
            coords.astype("f"),
            cv2.INTER_LINEAR,
        )
        strength[lo, hi] = np.clip(contrast, -55, 65).mean(axis=1)
    # Fit six evenly spaced lines, permitting the neck to widen towards the body.
    half = max(3, int(0.033 * length))
    mids = np.arange(pad - half, pad + half + 1, 2)
    widths = np.arange(round(0.072 * length), round(0.128 * length) + 1, 2)
    starts, ends = np.meshgrid(mids, mids, indexing="ij")
    best = None
    for w in widths:
        a = np.rint(starts[:, :, None] + w * np.linspace(-0.5, 0.5, 6)).astype(int)
        for z in range(w, round(1.42 * w) + 1, 2):
            b = np.rint(ends[:, :, None] + z * np.linspace(-0.5, 0.5, 6)).astype(int)
            if b.max() >= height or b.min() < 0:
                continue
            scores = strength[a, b]
            ratings = scores.clip(0, 27).sum(axis=2) + scores.min(axis=2).clip(-15, 10) * 2
            i, j = np.unravel_index(ratings.argmax(), ratings.shape)
            if best is None or ratings[i, j] > best[0]:
                best = (ratings[i, j], a[i, j], b[i, j], scores[i, j])
    if best is None:
        return None
    value, a, b, scores = best
    if value < 39 or (scores > 3).sum() < 5:
        return None
    near, far = a[[0, -1]] + row - pad, b[[0, -1]] + row - pad
    # Wound bass strings give broader highlights. Use the contrast integral
    # on all six trajectories to tolerate individual missing highlights.
    samples = a[:, None] + (b - a)[:, None] * t
    width = np.zeros(6)
    for dy in (-1, 0, 1):
        highlight = cv2.remap(
            ridge,
            np.broadcast_to(np.arange(len(x), dtype="f"), samples.shape),
            (samples + dy).astype("f"),
            cv2.INTER_LINEAR,
        )
        width += np.median(highlight.clip(0, 85), axis=1)
    if np.dot(width, [3, 2, 1, -1, -2, -3]) > 0:
        near, far = near[::-1], far[::-1]
    return near, far, value


def long_board(gray):
    candidates = []
    for row, axis, loc in _axes(gray):
        # Project tilted wires to the centre line rather than using midpoints
        # that shift when part of a wire is occluded.
        dx, dy = (loc[:, 1] - loc[:, 0]).T
        slope = dx / dy
        centers = loc[:, 0, 0] + slope * (row - loc[:, 0, 1])
        for sign in (1, -1):
            fit = _fit(centers * sign, max(gray.shape))
            if not fit:
                continue
            quality, wires = fit
            basis = axis.copy()
            basis[:, 0] *= sign
            strings = _strings(gray, basis, row, wires)
            if strings is None:
                continue
            near, far, contrast = strings
            tilt = np.polyfit(centers, slope, 1)
            corners = []
            for x, y in [
                (wires[0], near[0]),
                (wires[12], far[0]),
                (wires[12], far[1]),
                (wires[0], near[1]),
            ]:
                corners.append(basis @ [x + sign * np.polyval(tilt, x * sign) * (y - row), y])
            candidates.append(
                (
                    float(min(0.91, quality / 30 * 0.75 + contrast / 800)),
                    np.asarray(corners, np.float32),
                )
            )
    if len(candidates) == 1:
        return candidates[0]
    return None
