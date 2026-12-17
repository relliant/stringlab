"""Conservative, single-frame guitar calibration.

Try a visible nut and six parallel strings first. For longer necks, also
fit the projected fret grid and estimate the nut from the first fret.
"""

import cv2
import numpy as np


def _peaks(values, threshold, separation):
    """Greedy non-maximum suppression, returning locations in image order."""
    work = values.astype(float).copy()
    found = []
    while work.size and work.max() >= threshold:
        i = int(work.argmax())
        found.append(i)
        work[max(0, i - separation) : i + separation + 1] = 0
    return sorted(found)


def _candidate(gray, angle):
    h, w = gray.shape
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    # Keep the whole rotated image, including a nut near an image edge.
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    rw, rh = int(w * c + h * s + 2), int(h * c + w * s + 2)
    matrix[:, 2] += (rw / 2 - center[0], rh / 2 - center[1])
    rotated = cv2.warpAffine(gray, matrix, (rw, rh), borderValue=127)
    edges = cv2.Canny(rotated, 50, 140)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, 35, minLineLength=max(35, int(min(h, w) * 0.16)), maxLineGap=12
    )
    if lines is None:
        return []
    horizontal = []
    for x1, y1, x2, y2 in lines[:, 0]:
        if abs(x2 - x1) > max(35, min(h, w) * 0.16) and abs(y2 - y1) < abs(x2 - x1) * 0.055:
            horizontal.append((min(x1, x2), max(x1, x2), (y1 + y2) / 2))
    if len(horizontal) < 6:
        return []
    # Use the longest line's extent to find coherent, overlapping strings.
    results = []
    for left, right, row in sorted(horizontal, key=lambda p: p[1] - p[0], reverse=True)[:12]:
        length = right - left
        if length < min(h, w) * 0.3:
            continue
        votes = np.zeros(rh, float)
        for x1, x2, y in horizontal:
            overlap = max(0, min(right, x2) - max(left, x1))
            if overlap > length * 0.3:
                votes[round(y)] += overlap / length
        votes = cv2.GaussianBlur(votes[:, None], (1, 5), 0).ravel()
        peaks = _peaks(votes, max(0.35, votes.max() * 0.08), 2)
        if len(peaks) > 32:
            continue
        for first in peaks:
            for last in peaks:
                if last - first < 15 or last - first > min(h, w) * 0.24 or not first <= row <= last:
                    continue
                spacing = (last - first) / 5
                selected = []
                for j in range(6):
                    options = [p for p in peaks if abs(p - (first + j * spacing)) < spacing * 0.22]
                    if not options:
                        break
                    selected.append(max(options, key=lambda p: votes[p]))
                if len(selected) != 6 or len(set(selected)) != 6:
                    continue
                result = _wires(rotated, edges, matrix, left, right, selected)
                if result is not None:
                    results.append(result)
    return results


def _wires(gray, edges, matrix, left, right, rows):
    top, bottom = rows[0], rows[-1]
    width = bottom - top
    if width < 15:
        return None
    # Fret wires must cross nearly the whole string set. A vertical opening
    # suppresses strings and texture while preserving the transverse wires.
    crop = edges[max(0, top - 2) : min(edges.shape[0], bottom + 3)]
    vertical = cv2.morphologyEx(
        crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    )
    strength = (vertical > 0).sum(axis=0).astype(float)
    peaks = _peaks(strength, width * 0.55, 3)
    peaks = [p for p in peaks if left - width <= p <= right + width]
    if not 13 <= len(peaks) <= 44:
        return None
    # A nut is a wider bright transverse feature than ordinary fret wires.
    # Estimate its width using the average grey profile across the strings.
    profile = gray[top : bottom + 1].mean(axis=0)
    best = []
    for nut in peaks:
        for end in peaks:
            span = end - nut
            if abs(span) < width * 3.5:
                continue
            expected = nut + span * (1 - 2 ** (-np.arange(13) / 12)) / 0.5
            if min(expected) < 3 or max(expected) >= len(profile) - 3:
                continue
            tolerance = max(2.5, abs(span) * 0.009)
            matches = [min(peaks, key=lambda p: abs(p - x)) for x in expected]
            if len(set(matches)) < 12 or max(abs(a - b) for a, b in zip(matches, expected)) > tolerance:
                continue

            # A wide nut is needed to resolve absolute fret numbering. This
            # also rejects an arbitrary twelve-wire window in a long grid.
            def thickness(x):
                local = profile[max(0, x - 5) : x + 6]
                baseline = np.percentile(local, 20)
                return int(
                    np.count_nonzero(local > baseline + max(10, (local.max() - baseline) * 0.55))
                )

            nut_width = thickness(nut)
            fret_width = np.median([thickness(x) for x in matches[1:]])
            if nut_width < max(3, fret_width * 1.6):
                continue
            # Six strings alone cannot determine which is high E. Require a
            # measurable increase in apparent string width toward the low E.
            string_widths = []
            lo, hi = sorted((nut, end))
            for y in rows:
                band = gray[max(0, y - 3) : y + 4, lo:hi].mean(axis=1)
                base = np.median(band)
                string_widths.append(float(np.sum(np.abs(band - base))))
            if abs(string_widths[0] - string_widths[-1]) < 3:
                continue
            # Match the selected wire locations, not their predictions.
            n, e = matches[0], matches[-1]
            if string_widths[0] < string_widths[-1]:
                corners = np.array([[n, top], [e, top], [e, bottom], [n, bottom]], np.float32)
            else:
                corners = np.array([[n, bottom], [e, bottom], [e, top], [n, top]], np.float32)
            inverse = cv2.invertAffineTransform(matrix)
            corners = cv2.transform(corners[None], inverse)[0]
            error = np.mean(np.abs(np.asarray(matches) - expected)) / tolerance
            best.append((float(1 - error * 0.2), corners))
    if not best:
        return None
    best.sort(key=lambda item: item[0], reverse=True)
    if any(np.max(np.linalg.norm(best[0][1] - item[1], axis=1)) > width * 0.3 for item in best[1:]):
        return None
    return best[0]


def detect_board(frame: np.ndarray) -> dict | None:
    """Locate nut-to-12th-fret corners in a BGR frame, or decline detection.

    Confidence measures geometric fit and is not a calibrated probability.
    Coordinates follow vision._calibration and are normalized by size minus one.
    """
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or min(frame.shape[:2]) < 64
    ):
        return None
    h, w = frame.shape[:2]
    if max(h, w) > 1440:
        scale = 1280 / max(h, w)
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 140)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, 45, minLineLength=max(40, int(min(h, w) * 0.3)), maxLineGap=12
    )
    # Short, transverse fret wires can still locate a neck with no long strings.
    bins = np.zeros(180, float)
    for x1, y1, x2, y2 in lines[:, 0] if lines is not None else ():
        dx, dy = int(x2) - int(x1), int(y2) - int(y1)
        angle = round(np.degrees(np.arctan2(dy, dx))) % 180
        bins[angle] += np.hypot(dx, dy)
    smooth = sum(np.roll(bins, i) for i in range(-2, 3))
    angles = _peaks(smooth, smooth.max() * 0.3, 8) if smooth.any() else []
    candidates = []
    for angle in angles:
        angle = max(((angle + offset) % 180 for offset in range(-2, 3)), key=lambda i: bins[i])
        signed = angle if angle <= 90 else angle - 180
        found = _candidate(gray, signed)
        if not found:
            # Canny edges on thin diagonal strings can shift the Hough angle.
            for delta in (-2, 2):
                found.extend(_candidate(gray, signed + delta))
        candidates.extend(found)
    if not candidates:
        from .fret_grid import long_board

        result = long_board(gray)
        if result is None:
            return None
        candidates.append(result)
    candidates.sort(key=lambda c: c[0], reverse=True)
    score, corners = candidates[0]
    # Reject competing, geometrically different explanations.
    for other_score, other in candidates[1:]:
        if (
            other_score >= score - 0.05
            and np.max(np.linalg.norm(corners - other, axis=1)) > min(h, w) * 0.04
        ):
            return None
    if (
        not np.isfinite(corners).all()
        or np.any(corners[:, 0] < 0)
        or np.any(corners[:, 0] > w - 1)
        or np.any(corners[:, 1] < 0)
        or np.any(corners[:, 1] > h - 1)
        or not cv2.isContourConvex(corners.reshape(-1, 1, 2))
        or abs(cv2.contourArea(corners)) < h * w * 0.002
    ):
        return None
    # This suggestion claims a *full* nut-to-octave span. A short section
    # near the body can also fit the projected spacing of twelve wires.
    lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    if lengths[1::2].sum() < 5 * lengths[::2].sum():
        return None
    # Reject black strokes on flat white paper (e.g. scrolling TAB overlays).
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 1)
    pixels = gray[mask > 0]
    if np.mean(pixels > 235) > 0.65 and np.mean(pixels < 80) > 0.02:
        return None
    normalized = corners / np.array([w - 1, h - 1], np.float32)
    return {"corners": normalized.tolist(), "confidence": score, "reference_fret": 0, "span": 12}
