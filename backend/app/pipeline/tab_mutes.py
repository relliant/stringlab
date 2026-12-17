"""Read X strokes from a synchronized, highlighted six-line tablature overlay.

Never use a static printed score as a time reference. The staff, selected
measure and moving cursor must agree over multiple frames and measures.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from . import tab_symbols


@dataclass(frozen=True)
class View:
    time: float
    left: int
    right: int
    cursor: float
    marks: tuple[tuple[int, int, float], ...]
    pairs: tuple[tuple[int, int, int, int, int, float], ...] = ()
    symbols: tuple[tuple[int, int, str, int, int, int, float], ...] = ()


@lru_cache(maxsize=32)
def _digits(size):
    # Optional verification only. Never infer a new pitch from one isolated digit.
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 64)
    except OSError:
        return ()
    out = []
    for fret in range(1, 25):
        text = str(fret)
        image = Image.new("L", (100, 80))
        ImageDraw.Draw(image).text((0, 0), text, font=font, fill=255)
        ink = image.crop(image.getbbox())
        width = round(size * (1.03 if fret < 10 else 2.28))
        patch = np.asarray(ink.resize((width, round(size * 1.65)), Image.Resampling.LANCZOS))
        out.append(cv2.copyMakeBorder(patch, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0))
    return tuple(out)


def _pairs(gray, top, gap, cursor):
    size = round(gap * 0.48)
    xa, xb = max(0, round(cursor - 4 * gap)), min(gray.shape[1], round(cursor + 4 * gap))
    rows = []
    for i in range(6):
        y = round(top + i * gap)
        strip = gray[y - size - 1 : y + size + 2, xa:xb]
        hits = []
        if (
            strip.shape == (2 * size + 3, xb - xa)
            and xb - xa > 4 * size
            and np.count_nonzero(strip < 120) > size
        ):
            for fret, patch in enumerate(_digits(size), 1):
                response = cv2.matchTemplate(255 - strip, patch, cv2.TM_CCOEFF_NORMED).max(0)
                for col in np.flatnonzero(response > 0.65):
                    x = xa + int(col) + patch.shape[1] // 2
                    # Ignore digits enclosed by parentheses (secondary parts).
                    side = round(gap * 0.30)
                    left = xa + int(col)
                    right = left + patch.shape[1]
                    if left > side and right + side <= gray.shape[1]:
                        band = gray[y - size : y + size + 1]
                        if all(
                            (area.min(axis=1) < 155).mean() > 0.55
                            for area in (band[:, left - side : left], band[:, right : right + side])
                        ):
                            continue
                    hits.append((x, fret, float(response[col])))
        rows.append(hits)
    for i in range(4):
        for x, upper, a in rows[i]:
            for xx, lower, b in rows[i + 2]:
                if (
                    abs(x - xx) <= max(1, round(0.12 * gap))
                    and 0 <= upper - lower <= 4
                    and a + b >= 1.43
                ):
                    middle = max(
                        ((p, f) for u, f, p in rows[i + 1] if abs(u - x) <= 2 and p > 0.74),
                        default=(0, 0),
                    )[1]
                    yield round((x + xx) / 2), i + 1, upper, lower, middle, round((a + b) / 2, 3)


def _staff(gray):
    # Count long, thin, dark lines against a bright background. Require six
    # equally spaced rows, not fret wires, subtitle letters or rhythm beams.
    h = gray.shape[0]
    dark = (gray < 222).mean(axis=1)
    candidates = find_peaks(dark, height=0.36, distance=4)[0]
    best = None
    for top in candidates:
        if top < h * 0.45:
            continue
        for bottom in candidates[(candidates >= top + 35) & (candidates <= top + min(h * 0.28, 170))]:
            gap = (bottom - top) / 5
            rows = np.linspace(top, bottom, 6)
            nearest = candidates[np.abs(candidates[:, None] - rows).argmin(0)]
            if np.max(abs(nearest - rows)) > max(1.2, gap * 0.12):
                continue
            between = dark[np.rint(rows[:-1] + gap / 2).astype(int)]
            quality = dark[nearest].mean() - between.mean()
            if quality > 0.27 and (best is None or quality > best[0]):
                best = quality, int(top), gap
    return best[1:] if best else None


@lru_cache(maxsize=32)
def _cross(size):
    # A scale-normalized pair of diagonal ridges. Background, including
    # the gaps above and below the intersection, distinguishes X from 0/8.
    y, x = np.mgrid[-size : size + 1, -size : size + 1] / size
    d = np.abs(np.abs(x) - 0.78 * np.abs(y))
    return (np.exp(-0.5 * (d / 0.146) ** 2) * np.clip((0.94 - abs(y)) * 6, 0, 1)).astype("f")


def _marks(gray, top, gap, cursor):
    size = round(gap * 0.48)
    xa, xb = max(0, round(cursor - 4 * gap)), min(gray.shape[1], round(cursor + 4 * gap))
    for i in range(6):
        row = round(top + i * gap)
        cut = gray[row - size - 1 : row + size + 2, xa:xb]
        if cut.shape[1] < 2 * size + 1 or cut.shape[0] < 2 * size + 1:
            continue
        response = cv2.matchTemplate(255.0 - cut.astype("f"), _cross(size), cv2.TM_CCOEFF_NORMED).max(0)
        for j in np.flatnonzero(
            (response > 0.66) & (response == maximum_filter1d(response, size * 2 + 1))
        ):
            x = int(j) + xa + size
            # Parenthesized cues have dark arcs on BOTH sides of the cross.
            width = round(gap * 0.74)
            flank = round(gap * 0.42)

            def arc(a, b, row=row):
                region = gray[row - size : row + size + 1, max(0, a) : max(0, b)]
                return region.size and (region.min(axis=1) < 155).mean() > 0.55

            cue = arc(x - width, x - flank) and arc(x + flank + 1, x + width + 1)
            yield x, i + 1, round(float(response[j]), 3), bool(cue)


def _view(frame, t, staff):
    top, gap = staff
    # Inspect the blank strip above the staff, away from the note heads.
    strip = frame[round(top - 3.7 * gap) : round(top - 1.1 * gap)]
    if not len(strip):
        return None
    shade = cv2.reduce(strip, 0, cv2.REDUCE_AVG, dtype=cv2.CV_32F)[0]
    diff = shade[:, 2] - shade[:, 0]
    yellow = ((diff > 14) & (shade[:, 1] > 172) & (abs(shade[:, 2] - shade[:, 1]) < 24)).astype("uint8")
    mask = cv2.morphologyEx(yellow[None], cv2.MORPH_CLOSE, np.ones((1, round(gap * 1.6)), np.uint8))[0]
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
    if not len(edges):
        return None
    left, right = max(edges, key=lambda p: p[1] - p[0]).tolist()
    if right - left < 5 * gap or right - left > 0.99 * len(shade):
        return None
    band = strip[:, :, 2].astype("f")
    # A playhead darkens a narrow column along the entire blank strip.
    level = np.quantile(band[:, left:right], 0.8, axis=0)
    depth = np.median(level) - level
    peaks = np.flatnonzero((depth > 14) & (level > 135))
    if not len(peaks):
        level = np.median(band[:, left:right], axis=0)
        depth = np.median(level) - level
        peaks = np.flatnonzero((depth > 14) & (level > 135))
    if not len(peaks) or peaks[-1] - peaks[0] > gap * 0.56:
        return None
    cursor = left + float(np.average(peaks, weights=depth[peaks]))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = list(_marks(gray, top, gap, cursor))
    # Preserve parenthesized strokes unless a foreground X shares their column.
    marks = tuple(
        (x, s, p)
        for x, s, p, cue in found
        if not cue or not any(not other and abs(xx - x) <= 2 for xx, _, _, other in found)
    )
    try:
        symbols = tab_symbols.read(gray, top, gap, left, right, cursor)
    except (cv2.error, OSError, ValueError, RuntimeError, ImportError):
        # A missing font or failed optional matcher must not discard X/octaves.
        symbols = ()
    return View(t, left, right, cursor, marks, tuple(_pairs(gray, top, gap, cursor)), symbols)


def views(path, start, end, progress=None):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or not 1 <= fps <= 240:
            return
        first = max(0, int(start * fps))
        stop = int(end * fps)
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        staff = None
        sample = 0
        for i in range(first, stop):
            if not cap.grab():
                break
            if (i - first) % max(1, round(fps / (15 if staff else 2))):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            if frame.shape[1] > 1280:
                scale = 1280 / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if staff is None or sample % 9 == 0:
                staff = _staff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if staff:
                view = _view(frame, i / fps, staff)
                if view:
                    yield view
            if progress and sample % 30 == 0:
                progress((i - first) / max(stop - first, 1))
            sample += 1
    finally:
        cap.release()


def _crossings(frames, pairs=False):
    """Interpolate only across moving playheads on a common page."""
    columns = defaultdict(list)
    for frame in frames:
        for x, *key, prob in frame.pairs if pairs else frame.marks:
            if frame.left - 1 <= x < frame.right - 3:
                columns[(x, tuple(key))].append((frame.time, frame.cursor, prob))
    for (x, key), samples in columns.items():
        q = np.array(samples)
        cuts = (np.diff(q[:, 0]) > 0.215) | (np.diff(q[:, 1]) < -2)
        for part in np.split(q, np.flatnonzero(cuts) + 1):
            if len(part) < 2 or max(part[:, 2]) < (0.745 if pairs else 0.70):
                continue
            ta, xa, _ = part[0]
            tz, xz, _ = part[-1]
            if xz - xa < 3 or tz <= ta or xz - xa < 10 * (tz - ta):
                continue
            beyond = (x - np.clip(x, xa, xz)) * (tz - ta) / (xz - xa)
            if abs(beyond) > 0.085:
                continue
            t = float(np.interp(x, np.maximum.accumulate(part[:, 1]), part[:, 0]) + beyond)
            yield t, x, key, float(np.median(part[:, 2]))


def _alignment(frames, score, strokes):
    # The first moving cursor in a new measure gives the coarse shift. The
    # circular mean of the stroke phases corrects sub-division display latency.
    from itertools import pairwise

    quarter = 60 / score.bpm
    origin = (score.beats[0] if score.beats else 0) + score.video_offset
    bar = quarter * score.meter
    changes = {}
    for a, z in pairwise(frames):
        if not 0 < z.time - a.time < 0.25 or z.cursor - z.left > 0.21 * (z.right - z.left):
            continue
        if max(abs(a.left - z.left), abs(a.right - z.right)) < 0.25 * (z.right - z.left):
            continue
        i = round((z.time - origin) / bar)
        delta = origin + i * bar - z.time
        if abs(delta) < 0.8 * quarter:
            changes.setdefault(i, delta)
    if len(changes) < 3:
        return None
    offsets = np.array(list(changes.values()))
    coarse = np.median(offsets)
    if (abs(offsets - coarse) < 0.14 * quarter).mean() < 0.75:
        return None
    grid = quarter / 4
    if len(strokes) >= 5:
        phase = np.mean(
            np.exp(2j * np.pi * (origin - np.array([v[0] for v in strokes]) - coarse) / grid)
        )
        if abs(phase) < 0.42:
            return None
        coarse += np.angle(phase) * grid / (2 * np.pi)
    return float(coarse - origin), grid


def techniques(frames, score):
    if not any(v.symbols for v in frames):
        return []
    timing = _alignment(frames, score, list(_crossings(frames)) or list(_crossings(frames, True)))
    return tab_symbols.decode(frames, *timing) if timing else []


def legato_coverage(frames, score):
    """Only prefer written H/P where letters are legible and the cursor moves."""
    anchors = [
        n.beat for n in score.notes if n.technique_source == "tab" and n.technique in ("hammer", "pull")
    ]
    if len(anchors) < 2:
        return set()
    timing = _alignment(frames, score, list(_crossings(frames)) or list(_crossings(frames, True)))
    if not timing:
        return set()
    shift, grid = timing
    covered = set()
    for a, z in itertools.pairwise(frames):
        dt = z.time - a.time
        if (
            0 < dt <= 0.215
            and z.cursor - a.cursor > 10 * dt
            and abs(a.left - z.left) < 4
            and abs(a.right - z.right) < 4
        ):
            covered.update(round((t + shift) / grid) / 4 for t in (a.time, z.time))
    nearby = {beat + i / 4 for beat in anchors for i in range(-12 * score.meter, 12 * score.meter + 1)}
    return covered & nearby


def decode(frames, score):
    """Return quantized measure-relative evidence in quarter notes."""
    strokes = sorted(_crossings(frames))
    pairs = sorted(_crossings(frames, True))
    if not strokes and not pairs:
        return {}, {}
    timing = _alignment(frames, score, strokes or pairs)
    if timing is None:
        return {}, {}
    shift, grid = timing
    hits = defaultdict(set)
    last = {}
    for t, x, (string,), _ in strokes:
        pos = (t + shift) / grid
        cell = round(pos)
        beat = cell / 4
        if string in last:
            prev, col, played = last[string]
            # Close but physically distinct columns in a fast run. A page
            # redraw of the same column must not become a 32nd-note repeat.
            if 0.32 < pos - prev < 0.70 and 5 <= x - col <= 36 and played % 0.25 == 0:
                beat = played + 0.125
        if beat >= 0:
            hits[beat].add(string)
            last[string] = pos, x, beat
    shapes = {}
    for t, _, (s, hi, lo, mid), strength in pairs:
        if hi + score.tuning[s - 1] - lo - score.tuning[s + 1] != 12 or hi + score.capo > 24:
            continue
        beat = round((t + shift) / grid) / 4
        if beat < 0 or {s, s + 2}.intersection(hits.get(beat, ())):
            continue
        if (
            mid + score.tuning[s] - lo - score.tuning[s + 1] != 7
            or mid + score.capo > 24
            or s + 1 in hits.get(beat, ())
        ):
            mid = 0
        if beat not in shapes or strength > shapes[beat][-1]:
            shapes[beat] = (s, hi, lo, mid, strength)
    return dict(hits), shapes
