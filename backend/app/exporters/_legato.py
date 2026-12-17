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
        # Until the domain resolver is installed, do not guess connections.
        links = {}
    else:
        links = module.links(notes)
    invalid = sum(note.technique in ("hammer", "pull") and note.id not in links for note in notes)
    return links, invalid
