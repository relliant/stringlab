"""Read printed playing techniques on a moving, already located TAB staff."""

import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d


@dataclass(frozen=True)
class Symbol:
    kind: str
    string: int
    fret: int
    target: int | None
    beat: float
    end: float | None
    strength: float
    bend_semitones: float | None = None


@lru_cache(maxsize=24)
def _templates(size):
    from PIL import Image, ImageDraw, ImageFont

    def font(*names):
        for name in names:
            try:
                return ImageFont.truetype(name, 88)
            except OSError:
                continue
        return None

    serif = font("LiberationSerif-Regular.ttf", "DejaVuSerif.ttf")
    sans = font("FreeSans.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf")
    italic = font("LiberationSerif-Italic.ttf", "DejaVuSerif-Italic.ttf") or serif
    if not serif or not sans:
        return (), ()

    def ink(value, face, width, height):
        img = Image.new("L", (300, 130))
        ImageDraw.Draw(img).text((0, 0), str(value), font=face, fill=255)
        glyph = img.crop(img.getbbox())
        wh = (round(size * width), round(size * height))
        return np.pad(np.asarray(glyph.resize(wh, Image.Resampling.LANCZOS)), 1)

    labels = [
        ("half", ink("½", serif, 0.77, 0.70), 0.72),
        ("hammer", ink("H", serif, 0.7, 0.62), 0.68),
        ("pull", ink("P", serif, 0.54, 0.62), 0.76),
        ("slide", ink("sl.", italic, 0.77, 0.7), 0.57),
        ("palm_mute", ink("P.M.", serif, 1.54, 0.62), 0.74),
        ("palm_mute", ink("P.M.", sans, 1.62, 0.62), 0.74),
    ]
    numbers = []
    for f in range(25):
        width = 0.46 if f < 10 else 0.69 if f == 11 else 0.92 if f < 20 else 1
        numbers.append((f, ink(f, sans, 0.31 if f == 1 else width, 0.77)))
        if f >= 10:
            numbers.append((f, ink(f, sans, width + 0.08, 0.77)))
            numbers.append((f, ink(f, sans, width - 0.08, 0.77)))
    return tuple(labels), tuple(numbers)


def _frets(band, numbers, gap):
    # Suppress the isolated '1' and trailing digit of a two-digit fret.
    hits = []
    for fret, patch in numbers:
        if min(np.subtract(band.shape, patch.shape)) < 0:
            continue
        p = cv2.matchTemplate(band, patch, cv2.TM_CCOEFF_NORMED).max(0)
        bias = 0.08 if fret >= 10 else -0.16 if fret == 1 else 0.0
        for j in np.flatnonzero((p >= 0.65) & (p == maximum_filter1d(p, 5))):
            if fret >= 10:
                half = patch.shape[1] // 2
                if (
                    min(
                        np.sum(band[:, j : j + half] > 90),
                        np.sum(band[:, j + half : j + 2 * half] > 90),
                    )
                    < gap * 0.8
                ):
                    continue
            if fret == 1 and (band[:, j : j + patch.shape[1]].max(1) > 110).mean() > 0.9:
                continue  # A stem passing through this line.
            # Tall ink on both flanks encloses a secondary, parenthesized cue.
            edge = round(0.33 * gap)
            right = j + patch.shape[1]
            if (
                j >= edge
                and right + edge <= band.shape[1]
                and all(
                    (side.max(1) > 95).mean() > 0.55
                    for side in (band[:, j - edge : j], band[:, right : right + edge])
                )
            ):
                continue
            hits.append((float(p[j]) + bias, int(j) + patch.shape[1] // 2, fret, float(p[j])))
    chosen = []
    for _, col, fret, strength in sorted(hits, reverse=True):
        if all(abs(col - x) > gap * 0.74 for x, _, _ in chosen):
            chosen.append((col, fret, strength))
    return sorted(chosen)


def _labels(band, labels, gap):
    for kind, patch, cutoff in labels:
        if min(np.subtract(band.shape, patch.shape)) < 0:
            continue
        p = cv2.matchTemplate(band, patch, cv2.TM_CCOEFF_NORMED).max(0)
        for col in np.flatnonzero((p >= cutoff) & (p == maximum_filter1d(p, round(gap)))):
            yield kind, int(col) + patch.shape[1] // 2, float(p[col])


def _ornaments(band, gap):
    # A wave alternates above and below its baseline at least twice.
    h, w = band.shape
    if w < 2 * gap:
        return
    waves = []
    for sign in (-1, 1):
        y, x = np.mgrid[-round(0.32 * gap) : round(0.32 * gap) + 1, : round(1.42 * gap)] / gap
        ridge = np.exp(-0.5 * ((y - sign * 0.13 * np.sin(x * 2 * np.pi / 0.7)) / 0.069) ** 2).astype(
            "f"
        )
        if h < ridge.shape[0]:
            continue
        v = cv2.matchTemplate(band.astype("f"), ridge, 5).max(0)
        waves.extend(int(x) for x in np.flatnonzero(v > 0.68))
    previous = -2 * gap
    for x in sorted(waves):
        if x - previous > gap:
            yield "vibrato", x, 0.84
        previous = x
    # An upward arrow has a flared head and narrow vertical shaft. Look
    # for a separate amount label above it; do not infer the bend depth.
    th = round(0.46 * gap)
    stem = round(0.6 * gap)
    y, x = np.mgrid[: th + stem, -th : th + 1]
    arrow = np.where(y < th, abs(x) <= (y + 1) * 0.39, abs(x) <= gap * 0.052).astype("f")
    if h < arrow.shape[0] or w < arrow.shape[1]:
        return
    response = cv2.matchTemplate(band.astype("f"), arrow, 5)
    for j in np.flatnonzero(response.max(0) > 0.66):
        k = int(response[:, j].argmax())
        upper = band[max(0, k - round(1.45 * gap)) : max(0, k - round(0.22 * gap)), j : j + 2 * th + 1]
        if k > gap and np.count_nonzero(upper > 80) > gap:
            yield "bend", int(j) + th, 0.84


def _diagonal(row, a, b, up, gap):
    # Look for the rising or falling ridge in the gap *between* two digits.
    radius = round(0.27 * gap)
    if b - a < 1.15 * gap or b - a > 3.5 * gap:
        return False
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    ridge = np.exp(-0.5 * ((y + (x if up else -x)) / (gap * 0.095)) ** 2).astype("f")
    center = (a + b) // 2
    shift = round(0.13 * gap)
    strip = row[:, center - radius - shift : center + radius + shift + 1]
    return (
        strip.shape[1] >= ridge.shape[1] and cv2.matchTemplate(strip.astype("f"), ridge, 5).max() > 0.77
    )


def _arc(gray, a, b, row, gap):
    # A slur arches away from its string. A matching curve can corroborate
    # a letter but is never sufficient by itself to distinguish H/P from sl.
    width = b - a
    x = np.arange(width + 1)
    curve = 4 * x * (width - x) / (width * width)
    for side in (-1, 1):
        ys = np.rint(row + side * gap * (0.88 + 0.38 * curve)).astype(int)
        if ys.min() < 2 or ys.max() + 2 >= len(gray):
            continue
        region = gray[ys[:, None] + np.arange(-2, 3), a + x[:, None]]
        if (region.min(1) < 125).mean() > 0.68:
            return True
    return False


def read(gray, top, gap, left, right, cursor):
    """Match a label with adjacent digits on the same string, within one bar."""
    labels, numbers = _templates(round(gap))
    x0 = max(left, round(cursor - 6 * gap))
    x1 = min(right, round(cursor + 6 * gap))
    y0 = max(0, round(top - 4.3 * gap))
    band = 255 - gray[y0 : round(top - 0.65 * gap), x0:x1]
    if not numbers or not band.size:
        return ()
    signs = []
    if np.count_nonzero(band > 105) >= 0.45 * gap:
        signs = list(_labels(band, labels, gap))
        # Waves printed just above the first string need their entire
        # trough and the white margin below it for normalized correlation.
        signs.extend(_ornaments(255 - gray[y0 : round(top - 0.36 * gap), x0:x1], gap))
    halves = [x for k, x, _ in signs if k == "half"]
    signs = [v for v in signs if v[0] != "half"]
    out = []
    radius = round(0.55 * gap)
    for i in range(6):
        y = round(top + i * gap)
        row = 255 - gray[y - radius : y + radius + 1, x0:x1]
        if not row.size or np.count_nonzero(row > 120) < gap:
            continue
        digits = _frets(row, numbers, gap)
        for (a, fret, p), (b, dest, q) in itertools.pairwise(digits):
            if fret != dest and min(p, q) > 0.72 and _diagonal(row, a, b, dest > fret, gap):
                out.append((a + x0, b + x0, "slide", i + 1, fret, dest, round((p + q + 1.60) / 4, 3)))
        for kind, x, prob in signs:
            for j, (a, fret, p) in enumerate(digits):
                if abs(x - a) > 3 * gap:
                    continue
                b, dest, q = a, -1, p
                if kind in ("hammer", "pull", "slide"):
                    if j + 1 >= len(digits):
                        continue
                    b, dest, q = digits[j + 1]
                    if (
                        not a < x < b
                        or abs((a + b) / 2 - x) > gap * 0.57
                        or b - a > 4 * gap
                        or dest == fret
                        or kind == "hammer"
                        and dest < fret
                        or kind == "pull"
                        and dest > fret
                    ):
                        continue
                elif kind == "bend":
                    if not 0.65 * gap < x - a < 2.9 * gap:
                        continue
                elif kind == "vibrato":
                    if not -1.35 * gap <= x - a < 1.04 * gap:
                        continue
                elif abs(x - a) > gap:
                    continue
                quality = (prob * 2 + p + q) / 4
                if b > a and _arc(gray, x0 + a, x0 + b, y, gap):
                    quality = min(1, quality + 0.035)
                tag = (
                    "bend_half"
                    if kind == "bend" and any(abs(x - h) < 0.32 * gap for h in halves)
                    else kind
                )
                out.append((a + x0, b + x0, tag, i + 1, fret, dest, round(quality, 3)))
    return tuple(out)


def _cross(samples, x):
    t, cursor, _ = samples.T
    beyond = x - np.clip(x, cursor[0], cursor[-1])
    delta = beyond * (t[-1] - t[0]) / (cursor[-1] - cursor[0])
    if abs(delta) <= 0.085:
        return float(np.interp(x, np.maximum.accumulate(cursor), t) + delta)
    return None


def decode(frames, shift, grid):
    """Require repeated readings and a moving cursor crossing both printed frets."""
    observations = defaultdict(list)
    for view in frames:
        for a, b, kind, string, fret, dest, quality in view.symbols:
            if view.left <= a <= b < view.right:
                observations[a, b, kind, string, fret, dest].append((view.time, view.cursor, quality))
    found = {}
    for (a, b, kind, string, fret, dest), points in observations.items():
        q = np.asarray(points)
        cuts = (np.diff(q[:, 0]) > 0.215) | (np.diff(q[:, 1]) < -2)
        for part in np.split(q, np.flatnonzero(cuts) + 1):
            if (
                len(np.unique(part[:, 0])) < 3
                or np.ptp(part[:, 0]) <= 0
                or part[-1, 1] - part[0, 1] < max(4, 10 * np.ptp(part[:, 0]))
            ):
                continue
            first = _cross(part, a)
            last = _cross(part, b)
            if first is None or last is None:
                continue
            beat = round((first + shift) / grid) / 4
            end = round((last + shift) / grid) / 4
            if beat < 0 or (dest >= 0 and not 0.25 <= end - beat <= 1.5):
                continue
            strength = round(float(np.median(part[:, 2])), 3)
            label = "bend" if kind == "bend_half" else kind
            amount = 1.0 if kind == "bend_half" else None
            key = (beat, string, label)
            if strength < 0.70 or (key in found and found[key].strength >= strength):
                continue
            found[key] = Symbol(
                label,
                string,
                fret,
                None if dest < 0 else dest,
                beat,
                None if dest < 0 else end,
                strength,
                amount,
            )
    return sorted(found.values(), key=lambda m: m.beat)
