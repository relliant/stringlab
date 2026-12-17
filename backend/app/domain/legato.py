"""A hammer-on or pull-off belongs to its destination in the editor."""

from collections import Counter, defaultdict
from itertools import pairwise

from .score import Note

LEGATO = ("hammer", "pull")


def _adjacent(notes):
    strings = defaultdict(list)
    for n in notes:
        if n.string:
            strings[n.string].append(n)
    for row in strings.values():
        counts = Counter(n.beat for n in row)
        for a, b in pairwise(sorted(row, key=lambda n: n.beat)):
            if counts[a.beat] == counts[b.beat] == 1 and abs(a.beat + a.length - b.beat) <= 0.001:
                yield a, b


def links(notes: list[Note]) -> dict[str, Note]:
    """Resolve legacy marks too, but never search past a conflicting attack."""
    return {
        b.id: a
        for a, b in _adjacent(notes)
        if b.technique in LEGATO
        and b.legato_from in (None, a.id)
        and a.technique not in ("dead", "slide", "bend")
        and (a.fret < b.fret if b.technique == "hammer" else a.fret > b.fret)
    }


def slides(notes: list[Note]) -> dict[str, Note]:
    return {
        a.id: b
        for a, b in _adjacent(notes)
        if a.technique == "slide"
        and a.slide_to == b.id
        and a.fret != b.fret
        and b.technique not in ("dead", *LEGATO)
    }


def endpoints(notes: list[Note]) -> set[str]:
    pairs = links(notes) | slides(notes)
    return set(pairs) | {a.id for a in pairs.values()}


def reserved(notes: list[Note], lo: float, hi: float) -> set[str]:
    """Keep an entire chain if any endpoint must survive a region replacement."""
    neighbors = defaultdict(set)
    for target, source in (links(notes) | slides(notes)).items():
        neighbors[target].add(source.id)
        neighbors[source.id].add(target)
    keep = {n.id for n in notes if n.locked or n.source == "manual" or not lo <= n.start < hi}
    pending = list(keep.intersection(neighbors))
    while pending:
        for other in neighbors[pending.pop()] - keep:
            keep.add(other)
            pending.append(other)
    return keep


def validate_edit(notes: list[Note], previous: list[Note]) -> None:
    """Persist explicit links. Unrelated edits may leave an old orphan untouched."""
    old = {n.id: n for n in previous}
    before, after = links(previous), links(notes)
    connected = after | slides(notes)
    fields = ("string", "fret", "beat", "start")
    moved = {
        n.id
        for n in notes
        if n.id not in old or any(getattr(old[n.id], k) != getattr(n, k) for k in fields)
    }
    for n in notes:
        prior = old.get(n.id)
        if prior and prior.slide_to and n.technique == "slide" and prior.slide_to != n.slide_to:
            raise ValueError("滑音目标已改变，请先取消滑音再重新连接")
        # A printed connection describes both frets, including the endpoint
        # that carries no technique of its own.
        if (
            n.id in moved
            or (n.id in connected and connected[n.id].id in moved)
            or prior.technique != n.technique
            or prior.slide_to != n.slide_to
            or prior.bend_semitones != n.bend_semitones
            or prior.technique_source != n.technique_source
            or prior.technique_confidence != n.technique_confidence
        ):
            n.technique_source = n.technique_confidence = None
        if n.technique not in LEGATO:
            continue
        source = after.get(n.id)
        if not source:
            if n.id not in before and prior == n and n.legato_from is None:
                continue
            raise ValueError("击勾弦须连接同弦紧邻的两个实音，时值相接，击弦上行、勾弦下行")
        if n.id in before and before[n.id].id != source.id and prior.technique == n.technique:
            raise ValueError("击勾弦来源音已改变，请先取消目标音技巧再重新连接")
        n.legato_from = source.id
