"""Pairwise ranking of whole, already playable guitar phrases."""

import json
from itertools import groupby, pairwise
from math import isfinite
from pathlib import Path

import numpy as np

from .. import store

NAME = "phrase_ranker.json"
FEATURES = (
    "span",
    "reach",
    "fingers",
    "shift",
    "jump",
    "skip",
    "repluck_switch",
    "crossing",
    "changed",
    "unplaced",
    "boundary",
)


def features(notes, proposal, boundary, neighbors):
    """Mean evidence per attack or chord. No recording identity or annotated notes."""
    n = len(notes)
    # Candidate generation already uses the timbre network. Scoring its training
    # recordings a second time by tone confidence overweights familiar sounds.
    changed = sum(
        b.string is not None and a.string != b.string for a, b in zip(notes, proposal, strict=True)
    )
    unplaced = sum(a.string is None for a in proposal)

    active = [a for a in boundary if a.string and a.beat < notes[0].beat]
    span = reach = fingers = shift = jump = skip = switch = crossing = 0.0
    centers = []
    last = {}
    groups = 0
    for beat, chord in groupby(proposal, key=lambda a: a.beat):
        groups += 1
        active = [a for a in active if a.beat + a.length > beat]
        for note in chord:
            if not note.string:
                continue
            active.append(note)
            switch += last.get(note.pitch, note.string) != note.string
            last[note.pitch] = note.string
        frets = [a.fret for a in active if a.fret]
        if frets:
            lo, hi = min(frets), max(frets)
            span += (hi - lo) / 4
            reach += 5 * (2 ** (-lo / 12) - 2 ** (-hi / 12))
            fingers += len(set(frets)) / 4
            centers.append((lo + hi) / 2)
        crossing += sum(a.string < b.string and a.pitch < b.pitch for a in active for b in active)
    for a, b in pairwise(centers):
        shift += abs(a - b) / 4
        jump += abs(a - b) > 3
    for a, b in pairwise(proposal):
        if a.string and b.string and a.beat != b.beat:
            skip += max(0, abs(a.string - b.string) - 1)
    edges = 0.0
    if centers:
        for before, edge in [(True, centers[0]), (False, centers[-1])]:
            context = [a for a in neighbors if a.fret and (a.beat < notes[0].beat) == before]
            if context:
                neighbor = context[-1] if before else context[0]
                endpoint = notes[0] if before else notes[-1]
                if abs(neighbor.start - endpoint.start) < 1.0:
                    edges += abs(neighbor.fret - edge) / 12
    return np.array(
        [
            span / groups,
            reach / groups,
            fingers / groups,
            shift / groups,
            jump / groups,
            skip / n,
            switch / n,
            crossing / groups,
            changed / n,
            unplaced / n,
            edges,
        ]
    )


def load(path: Path | None = None):
    try:
        with (path or store.DATA / "weights" / NAME).open("rb") as file:
            data = file.read(16385)
        if len(data) > 16384:
            return None
        obj = json.loads(data)
        if (
            not isinstance(obj, dict)
            or type(obj.get("version")) is not int
            or obj["version"] != 1
            or obj.get("features") != list(FEATURES)
        ):
            return None
        weights = obj.get("weights")
        if (
            not isinstance(weights, list)
            or len(weights) != len(FEATURES)
            or not all(type(v) in (int, float) and isfinite(v) and abs(v) <= 1000 for v in weights)
        ):
            return None
        return np.asarray(weights, dtype=float)
    except (OSError, ValueError, OverflowError, RecursionError):
        return None
