"""Resolve destination-marked legato links for the notation exporters."""

from importlib import import_module


def resolve(notes):
    """Return destination-to-source links and the number of unresolved marks.

    The domain resolver is authoritative when available.  The fallback lets the
    exporters work while that module is being developed.
    """
    try:
        module = import_module("backend.app.domain.legato")
    except ModuleNotFoundError as exc:
        if exc.name != "backend.app.domain.legato":
            raise
        previous = {}
        links = {}
        for note in sorted(notes, key=lambda n: (n.beat, n.id)):
            if note.string is None:
                continue
            source = previous.get(note.string)
            if (
                note.technique in ("hammer", "pull")
                and source is not None
                and source.beat < note.beat
                and source.technique != "dead"
                and ((note.pitch > source.pitch) if note.technique == "hammer" else (note.pitch < source.pitch))
            ):
                links[note.id] = source
            previous[note.string] = note
    else:
        links = module.links(notes)
    invalid = sum(note.technique in ("hammer", "pull") and note.id not in links for note in notes)
    return links, invalid
