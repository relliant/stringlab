"""Locate the fretting hand on a partly visible, dot-inlaid guitar neck.

The estimate is a range of physical frets. No string order or individual
finger contacts are inferred from a silhouette.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Neck:
    origin: np.ndarray
    axis: np.ndarray
    across: np.ndarray
    width: float
    wires: np.ndarray
    hits: np.ndarray

    def point(self, distance, height):
        return (
            self.origin
            + np.asarray(distance)[..., None] * self.axis
            + np.asarray(height)[..., None] * self.across * self.width
        )


def _bands(gray):
    """Find a line through transverse segments without assuming a square view."""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    size = max(gray.shape)
    segments = lines.reshape(-1, 2, 2)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    keep = np.where((lengths > max(10, size * 0.019)) & (lengths < size * 0.17))[0]
    if len(keep) < 14:
        return
    if len(keep) > 500:
        keep = keep[np.argsort(-lengths[keep])[:500]]
    length = lengths[keep]
    direction = delta[keep] / length[:, None]
    mid = segments[keep].mean(axis=1)
    i, j = np.where(np.triu(abs(direction @ direction.T) > 0.996, 1))
    diff = mid[j] - mid[i]
    distance = np.linalg.norm(diff, axis=1)
    use = (
        (distance > size * 0.18)
        & (abs((diff * direction[i]).sum(axis=1)) < distance * 0.64)
        & (abs(length[i] - length[j]) < 0.47 * np.maximum(length[i], length[j]))
    )
    sel = np.flatnonzero(use)
    if not len(sel):
        return
    sel = sel[:: max(1, len(sel) // 450)]
    anchor = i[sel]
    axis = diff[sel] / distance[sel, None]
    normal = axis[:, ::-1] * [1, -1]
    gap = abs(normal @ mid.T - (normal * mid[anchor]).sum(axis=1)[:, None])
    scale = length[anchor, None]
    matches = (
        (gap < scale * 0.235)
        & (abs(direction[anchor] @ direction.T) > 0.993)
        & (length > scale * 0.55)
        & (length < scale * 1.65)
    )
    used = np.zeros(len(mid), bool)
    count = matches.sum(axis=1)
    for k in np.argsort(-count):
        if count[k] < 14:
            break
        group = matches[k]
        if (group & ~used).sum() < 11:
            continue
        used |= group
        centers = mid[group]
        origin = centers.mean(axis=0)
        along = np.linalg.svd(centers - origin, full_matrices=False)[2][0]
        across = direction[group].copy()
        across[(across @ direction[anchor[k]]) < 0] *= -1
        perp = across.mean(axis=0)
        perp /= np.linalg.norm(perp)
        width = float(np.median(length[group]))
        # Intersect each segment with the common centre line, so a cropped
        # end of a wire does not change its estimated position along the neck.
        a, b = across.T
        x, y = (centers - origin).T
        dist = (x * b - y * a) / (along[0] * b - along[1] * a)
        dist.sort()
        cuts = np.flatnonzero(np.diff(dist) > width * 0.20) + 1
        wires = np.array([np.mean(c) for c in np.split(dist, cuts)])
        if 9 <= len(wires) <= 32 and np.ptp(wires) > 5.5 * width:
            yield origin, along, perp, width, wires
        if used.sum() > 100:
            break


_FRETS = 2 * (1 - 2 ** (-np.arange(25) / 12))
_SKEW = np.linspace(-0.15, 0.52, 45)[:, None]
_GRID = _FRETS * (1 + _SKEW) / (1 + _SKEW * _FRETS)


def _grid(wires, width):
    # Fit a projective image of equal-tempered fret spacing. Account for
    # cropped ends and spurious wires on the pickup or the player's hand.
    a, z = np.meshgrid(np.arange(3), np.arange(1, 4))
    a = a.ravel()
    z = z.ravel()
    n = np.arange(max(8, len(wires) - 5), 25)
    if not len(n):
        return
    size = (wires[-z] - wires[a])[:, None, None] / _GRID[:, n]
    valid = (size * _GRID[:, 1:2] > 0.51 * width) & (size * _GRID[:, 1:2] < 1.98 * width)
    i, j, k = np.where(valid)
    if not len(i):
        return
    pred = wires[a[i], None] + size[i, j, k, None] * _GRID[j]
    ix = np.searchsorted(wires, pred).clip(1, len(wires) - 1)
    dist = np.minimum(abs(wires[ix] - pred), abs(wires[ix - 1] - pred))
    spacing = np.diff(pred, axis=1, prepend=pred[:, 0:1] - (pred[:, 1:2] - pred[:, 0:1]))
    quality = np.maximum(0, 1 - (dist / (0.20 * spacing + 0.035 * width)) ** 2)
    quality[np.arange(25) > n[k, None]] = 0
    count = (quality > 0.25).sum(axis=1)
    score = quality.sum(axis=1) - 0.20 * (n[k] + 1 - count)
    best = score.argmax()
    hits = count[best]
    if hits < 9 or hits < len(wires) * 0.69 or hits < (n[k[best]] + 1) * 0.56:
        return
    return score[best], pred[best, : n[k[best]] + 1], quality[best, : n[k[best]] + 1] > 0.25


def locate(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for origin, along, perp, width, wires in _bands(gray):
        fits = []
        for sign in (1, -1):
            fit = _grid(wires[::sign] * sign, width)
            if fit:
                fits.append((fit[0], Neck(origin, along * sign, perp, width, *fit[1:])))
        fits.sort(key=lambda f: -f[0])
        if fits and (len(fits) == 1 or fits[0][0] > fits[1][0] + 1):
            yield fits[0][1]


def _strip(frame, neck):
    edge = neck.wires
    t = np.arange((len(edge) - 1) * 40) / 40
    xy = neck.point(np.interp(t, np.arange(len(edge)), edge)[None, :], np.arange(-32, 32)[:, None] / 54)
    return cv2.remap(frame, xy.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _dots(strip):
    # Inlays are compact spots near the middle of a fret, unlike a string or
    # fret edge. Use both polarities for light and dark woods.
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    data = cv2.GaussianBlur(gray.astype("f"), (5, 5), 1.25)
    cells = data.reshape(64, -1, 40)
    center = cells[8:56, :, 13:28]
    top, bottom = cells[:48, :, 13:28] - center, cells[16:, :, 13:28] - center
    candidates = []
    # High frets stretch an inlay horizontally when rectified. Search for
    # flanks at either radius, but require contrast across the strings too.
    for sign in (1, -1):
        vertical = np.minimum(sign * top, sign * bottom)
        horizontal = np.maximum.reduce(
            [
                np.minimum(
                    sign * (cells[8:56, :, 13 - d : 28 - d] - center),
                    sign * (cells[8:56, :, 13 + d : 28 + d] - center),
                )
                for d in (8, 12)
            ]
        )
        spots = (np.minimum(vertical, horizontal) * 0.65 + 0.35 * vertical).max(axis=2)
        # Wire segments can be clipped on either edge. Infer the inlay row
        # from repeated spots; one visible half of the octave pair can lie
        # well away from this row.
        aligned = cv2.dilate(spots, np.ones((13, 1), np.uint8))
        row = np.clip(aligned - 14, 0, 40).sum(axis=1).argmax()
        single = aligned[row]
        other = spots[abs(np.arange(len(spots)) - row) >= 13].max(axis=0)
        double = np.minimum(spots[:17].max(axis=0), spots[-17:].max(axis=0))
        octave = np.maximum(double, other * 0.55)
        candidates.append((single, octave))
    return max(candidates, key=lambda pair: np.clip(pair[0] - 14, 0, 45).sum())


def _cover(strip):
    # The hand replaces the board's texture across adjacent cells. Estimate
    # local board colour from the strip, not a skin-tone or wood preset.
    pixels = strip[10:54].reshape(44, -1, 40, 3)[:, :, 12:29].astype("f")
    colors = np.median(pixels, axis=(0, 2))
    delta = colors - np.median(colors, axis=0)
    chroma = delta - delta.mean(axis=1, keepdims=True)
    return np.linalg.norm(chroma, axis=1) + 0.34 * abs(delta.mean(axis=1))


def _offsets(single, double, covered):
    # Normalize to the contrast of this particular board, with a noise floor
    # so that low-texture regions cannot create their own evidence.
    scale = np.clip(np.percentile(single, 90), 26, 50)
    marks = np.clip((single - 13) / (scale - 13), 0, 1)
    marks[covered] = 0
    pair = np.clip((double - 13) / 20, 0, 1)
    pair[covered] = 0
    # Missing end wires are common. Equal spacing alone cannot identify
    # the absolute fret, so require the characteristic inlay sequence.
    starts = np.arange(0, min(11, 28 - len(single)))
    frets = starts[:, None] + np.arange(1, len(single) + 1)
    dot = np.isin(frets, [3, 5, 7, 9, 15, 17, 19, 21])
    octave = frets == 12
    votes = (marks * dot).sum(axis=1)
    twins = (pair * octave).sum(axis=1)
    noise = (marks * (~dot & ~octave)).sum(axis=1)
    score = votes + 1.8 * twins - 0.55 * noise
    best = score.argmax()
    if votes[best] + twins[best] < 2.75 or noise[best] > votes[best] * 0.55:
        return ()
    # If fret 12 is hidden, shifting two frets can preserve all single dots.
    # Keep the ambiguity explicit until neighbouring frames resolve it.
    return tuple(int(i) for i in np.flatnonzero(score[best] - score < 0.55))


@dataclass(frozen=True)
class Hand:
    center: float
    octave: np.ndarray
    axis: np.ndarray
    width: float


def _hand(strip, hits):
    color = _cover(strip)
    covered = color > max(23, 1.75 * np.median(color))
    offsets = _offsets(*_dots(strip), covered)
    if not offsets:
        return ()
    indices = np.flatnonzero(covered)
    spans = []
    for run in np.split(indices, np.where(np.diff(indices) > 1)[0] + 1):
        if not 2 <= len(run) <= 8:
            continue
        left, right = run[0], run[-1] + 1
        if left < 1 or right >= len(covered):
            continue
        # A colour change alone might be the pickup, a reflection or a decal.
        # Demand a break in the wire sequence, bounded on both sides.
        if hits[: left + 1].sum() < 2 or hits[right:].sum() < 2:
            continue
        if hits[left + 1 : right].mean() > 0.5:
            continue
        missing = np.flatnonzero(~hits[max(0, left - 1) : right + 2]) + max(0, left - 1)
        wire_center = float(np.median(missing)) + 0.5
        spans.append((0.5 * (wire_center + (left + right + 1) / 2), right))
    if len(spans) != 1:
        return ()
    center, end = spans[0]
    return tuple(
        (center + offset, 12 - offset)
        for offset in offsets
        if offset + end <= 24 and 0 <= 12 - offset < len(hits)
    )


def hand_candidates(frame) -> tuple[Hand, ...]:
    candidates = ()
    for neck in locate(frame):
        views = _hand(_strip(frame, neck), neck.hits)
        if views:
            if candidates:
                return ()  # Multiple necks: unknown audio source.
            candidates = tuple(
                Hand(center, neck.point(neck.wires[index], 0), neck.axis, neck.width)
                for center, index in views
            )
    return candidates
