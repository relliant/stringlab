"""Resolve score links first, then check them against the exported rhythm."""

from collections import Counter

from ..domain.legato import LEGATO, links, slides
from ..domain.score import Note


def resolve(notes: list[Note], warnings: list[str], events=None):
    """H/P is keyed by destination, slides by source. Events are (start, end, note)."""
    pairs = links(notes)
    targets = slides(notes)
    invalid = sum(note.technique in LEGATO and note.id not in pairs for note in notes)
    if invalid:
        warnings.append(f"{invalid} 个击弦或勾弦缺少有效连接，按普通音导出，请校对。")
    invalid = sum(note.technique == "slide" and note.id not in targets for note in notes)
    if invalid:
        warnings.append(f"{invalid} 个滑音缺少有效目标，按普通音导出，请校对。")
    missing = sum(note.technique == "bend" and note.bend_semitones is None for note in notes)
    if missing:
        warnings.append(f"{missing} 个推弦缺少幅度，按普通音导出，请校对。")
    if events is None or not (pairs or targets):
        return pairs, targets

    # Rounding can merge attacks on one string, drop an endpoint, or open a gap.
    # Never look for a replacement neighbour on the quantized grid.
    positions = {}
    attacks = Counter()
    for start, end, note in events:
        positions[note.id] = (start, end, note.string)
        attacks[note.string, start] += 1

    def preserved(source_id, target_id):
        if source_id not in positions or target_id not in positions:
            return False
        start, end, string = positions[source_id]
        stop, _, target_string = positions[target_id]
        return (
            string == target_string
            and start < end == stop
            and attacks[string, start] == attacks[string, stop] == 1
        )

    kept_pairs = {dst: src for dst, src in pairs.items() if preserved(src.id, dst)}
    kept_slides = {src: dst for src, dst in targets.items() if preserved(src, dst.id)}
    for label, omitted in (
        ("击弦或勾弦", len(pairs) - len(kept_pairs)),
        ("滑音", len(targets) - len(kept_slides)),
    ):
        if omitted:
            warnings.append(f"{omitted} 个{label}因量化或同弦冲突无法安全导出，按普通音导出，请校对。")
    return kept_pairs, kept_slides
