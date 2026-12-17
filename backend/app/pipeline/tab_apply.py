"""Fuse moving TAB evidence with an already transcribed guitar part."""

from bisect import bisect_left, insort
from collections import Counter, defaultdict
from uuid import uuid4

import numpy as np
import soundfile as sf

from ..domain.legato import LEGATO, endpoints
from ..domain.score import Note


def _supported(track, start, end, pitch):
    """Look for several resolved partials during the proposed missing attack."""
    from .transcribe import _read_segment

    rate = 22050
    y = _read_segment(track, start, min(end, start + 0.21), rate)
    if len(y) < 1280:
        return False
    frames = np.lib.stride_tricks.sliding_window_view(y, 1280)[::220]
    spec = np.abs(np.fft.rfft(frames * np.hanning(1280), 4096))
    f = 440 * 2 ** ((pitch - 69) / 12)
    freqs = f * np.arange(1, 9)
    bins = np.rint(freqs[freqs < rate * 0.48] * 4096 / rate).astype(int)
    if len(bins) < 3:
        return False
    width = np.maximum(3, np.rint(bins * 0.014).astype(int))
    peaks = np.stack(
        [spec[:, max(1, b - w) : b + w + 1].max(1) for b, w in zip(bins, width, strict=True)], 1
    )
    # A surviving overtone of another note is insufficient: at least one
    # odd harmonic must distinguish the source from the octave above it.
    maximum = spec.max(1)
    strong = peaks > maximum[:, None] * 0.24
    supported = (
        (strong.sum(1) >= 3) & strong[:, ::2].any(1) & (peaks.max(1) > 0.68 * maximum) & (maximum > 0.2)
    )
    return np.count_nonzero(supported) >= 2


def apply(score, symbols, path, section=None):
    if not symbols:
        return 0
    lo, hi = section or (0, score.duration)
    active = endpoints(score.notes)
    by_pitch = defaultdict(list)
    occupied = defaultdict(list)
    used = set()
    sources = set()
    tally = Counter()
    recovered = 0
    for n in score.notes:
        if n.technique != "dead":
            by_pitch[n.beat, n.pitch].append(n)
        if n.string:
            occupied[n.string].append((n.beat, n.id, n))
    for row in occupied.values():
        row.sort()

    def find(beat, pitch, string):
        hits = by_pitch.get((beat, pitch), ())
        return next((n for n in hits if n.string == string), hits[0] if len(hits) == 1 else None)

    def allowed(n, string):
        if n.locked or n.source == "manual" or n.id in active or not lo <= n.start < hi:
            return False
        return not (
            n.string != string and (n.id in used or n.visual_evidence in ("tip", "hand", "context"))
        )

    def free(string, start, end, exclude):
        row = occupied[string]
        j = max(0, bisect_left(row, (start,)) - 1)
        while j < len(row) and row[j][0] < end - 0.001:
            _, key, n = row[j]
            if key not in exclude and n.beat + n.length > start + 0.001:
                return False
            j += 1
        return True

    def place(n, string, fret):
        used.add(n.id)
        if n.string == string:
            return
        if n.string:
            row = occupied[n.string]
            row.pop(bisect_left(row, (n.beat, n.id)))
        n.string, n.fret = string, fret
        n.source = "vision"
        n.visual_evidence = None
        insort(occupied[string], (n.beat, n.id, n))

    def mark(n, m):
        n.technique = m.kind
        n.bend_semitones = m.bend_semitones
        n.technique_confidence = m.strength
        n.technique_source = "tab"
        tally[m.kind] += 1

    # Resolve a chain in playing order. Placing the first target can release
    # a prior reservation needed by the following pull-off or return slide.
    with sf.SoundFile(path) as track:
        for m in sorted(symbols, key=lambda sym: (sym.kind not in LEGATO, sym.beat, -sym.strength)):
            s = m.string
            if not 1 <= s <= 6 or not 0 <= m.fret <= 24 - score.capo or not 0.70 <= m.strength <= 1:
                continue
            if m.target is not None and (
                not 0 <= m.target <= 24 - score.capo
                or m.target == m.fret
                or m.end is None
                or m.end <= m.beat
                or m.kind == "hammer"
                and m.target < m.fret
                or m.kind == "pull"
                and m.target > m.fret
            ):
                continue
            tuning = score.tuning[s - 1] + score.capo
            a = find(m.beat, tuning + m.fret, s)
            if a and not allowed(a, s):
                continue
            if m.target is None:
                if (
                    m.kind not in ("vibrato", "bend", "palm_mute")
                    or not a
                    or a.technique not in (None, m.kind)
                    or (a.id in used and (m.kind != "vibrato" or a.id in sources))
                    or a.technique_source == "tab"
                ):
                    continue
                if a.string != s:
                    if (
                        m.kind != "vibrato"
                        or m.strength < 0.83
                        or not free(s, a.beat, a.beat + a.length, {a.id})
                    ):
                        continue
                    place(a, s, m.fret)
                mark(a, m)
                continue
            b = find(m.end, tuning + m.target, s)
            if not b or not allowed(b, s):
                continue
            missing = a is None
            if missing:
                # Restore only one side of a printed H/P. The other endpoint
                # must already sound at the expected pitch on this string.
                if (
                    m.kind not in LEGATO
                    or m.strength < 0.80
                    or b.string != s
                    or by_pitch.get((m.beat, tuning + m.fret))
                    or len(score.notes) >= 60000
                ):
                    continue
                start = (score.beats[0] if score.beats else 0) + m.beat * 60 / score.bpm
                if not lo <= start < b.start <= score.duration or b.start - start > 0.48:
                    continue
                if not _supported(track, start, b.start, tuning + m.fret):
                    continue
                a = Note(
                    id="t" + uuid4().hex,
                    pitch=tuning + m.fret,
                    beat=m.beat,
                    length=m.end - m.beat,
                    start=start,
                    end=b.start,
                    source="vision",
                    confidence=0.63,
                    candidates=score.positions(tuning + m.fret),
                )
            if (
                a.start >= b.start
                or a.beat + a.length < b.beat - 0.001
                or not free(s, a.beat, b.beat + b.length, {a.id, b.id})
            ):
                continue
            if m.kind in LEGATO:
                if a.technique not in (None, *LEGATO) or b.technique not in (None, "bend", "slide"):
                    continue
                if b.technique and (b.source != "audio" or b.slide_to):
                    continue
            elif (
                m.kind != "slide"
                or a.id in sources
                or b.technique in LEGATO
                or a.technique not in (None, "slide")
                or a.slide_to
            ):
                continue
            # Commit the pair only after checking both reservations. The
            # original media envelope is independent of the printed length.
            if missing:
                score.notes.append(a)
                by_pitch[a.beat, a.pitch].append(a)
                recovered += 1
            place(a, s, m.fret)
            place(b, s, m.target)
            a.length = b.beat - a.beat
            if m.kind in LEGATO:
                mark(b, m)
                b.legato_from = a.id
                sources.add(a.id)
            else:
                mark(a, m)
                a.slide_to = b.id
    if recovered:
        score.notes.sort(key=lambda note: note.beat)
    if tally:
        names = {
            "hammer": "击弦",
            "pull": "勾弦",
            "slide": "滑音",
            "bend": "推弦",
            "vibrato": "揉弦",
            "palm_mute": "掌根闷奏",
        }
        summary = "、".join(f"{names[k]} {n} 处" for k, n in tally.items())
        extra = f"，按泛音证据补回 {recovered} 个来源音" if recovered else ""
        score.warnings.append(f"附谱与音频共同支持{summary}{extra}。请核对弦品。")
    return sum(tally.values())
