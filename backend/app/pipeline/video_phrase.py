"""Estimate phrase fingerings from multiple independent views of the fretting hand."""

import itertools
from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from ..domain.score import Score
from .fretting import assign
from .hand_path import smooth_centers
from .neck_position import hand_candidates


@dataclass(frozen=True)
class Sample:
    time: float
    center: float
    shot: int
    begin: float = 0
    end: float = float("inf")


def _resolve(views, anchors):
    if len(views) == 1:
        return views[0]
    # Register the projected octave, not the position of the first visible
    # wire. Only unambiguous neighbours may vote; no recursive drift.
    choices = []
    for view in views:
        votes = sum(
            np.linalg.norm(view.octave - anchor.octave) < 0.65 * view.width
            for anchor in anchors
            if view.axis @ anchor.axis > 0.98
        )
        if votes >= 2:
            choices.append(view)
    return choices[0] if len(choices) == 1 else None


def _smooth(frames, shot, begin, end):
    samples = []
    for i, (time, views) in enumerate(frames):
        anchors = [
            v[0] for t, v in frames[max(0, i - 4) : i + 5] if len(v) == 1 and abs(t - time) <= 0.7
        ]
        hand = _resolve(views, anchors)
        if hand:
            samples.append(Sample(time, hand.center, shot))
    # Discard isolated matches, including outliers between two real positions.
    good = []
    for i, sample in enumerate(samples):
        if any(
            0 < abs(other.time - sample.time) <= 0.45 and abs(sample.center - other.center) <= 2
            for other in samples[max(0, i - 2) : i + 3]
        ):
            good.append(sample)
    if len(good) < 3:
        return []
    centers = smooth_centers((p.center, ()) for p in good)
    return [Sample(p.time, float(center), shot, begin, end) for p, center in zip(good, centers)]


def track_positions(frames):
    """Keep only short, continuous tracks in one shot. Never extrapolate past a cut."""
    result = []
    samples = []
    previous = last = None
    shot = 0
    begin = time = 0.0
    for time, frame, views in frames:
        hand = views[0] if views else None
        thumbnail = cv2.resize(frame, (48, 32), interpolation=cv2.INTER_AREA)
        cut = previous is not None and cv2.absdiff(previous, thumbnail).mean() > 33
        previous = thumbnail
        if last and hand:
            scale = max(last.width, hand.width)
            cut |= (
                last.axis @ hand.axis < 0.94
                or min(last.width, hand.width) < scale * 0.56
                or np.linalg.norm(last.octave - hand.octave) > scale * 3.5
            )
        if cut or (samples and time - samples[-1][0] > 0.55):
            result.extend(_smooth(samples, shot, begin, time))
            samples = []
            last = None
            shot += 1
            begin = time
        if hand:
            samples.append((time, views))
            last = hand
    result.extend(_smooth(samples, shot, begin, time + 1e-6))
    return result


def _frames(video, start, end, progress):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError("视频帧率无效")
        step = max(1, round(fps / (6 if end - start <= 600 else 3)))
        first = max(0, int(start * fps))
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            first = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        last_progress = -1
        for i in range(first, int(end * fps) + 1):
            if not cap.grab():
                break
            if (i - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            size = max(frame.shape[:2])
            if size > 960:
                frame = cv2.resize(
                    frame, None, fx=960 / size, fy=960 / size, interpolation=cv2.INTER_AREA
                )
            value = 82 + int(12 * (i / fps - start) / max(0.01, end - start))
            if progress and value > last_progress:
                progress(value, "识别品丝、品位点和按弦手")
                last_progress = value
            yield i / fps, frame, hand_candidates(frame)
    finally:
        cap.release()


def _at(time, track, times):
    # Require a nearby frame and independent support on the same side of a cut.
    i = bisect_left(times, time)
    near = sorted(
        (p for p in track[max(0, i - 3) : i + 3] if p.begin <= time < p.end),
        key=lambda p: abs(p.time - time),
    )
    if not near or time < 0 or abs(near[0].time - time) > 0.29:
        return None
    nearest = near[0]
    for p in near[1:]:
        if abs(p.time - time) > 0.52:
            break
        if p.shot == nearest.shot and abs(p.center - nearest.center) <= 2:
            return nearest
    return None


def _runs(score, track, section):
    times = [p.time for p in track]
    group = []
    notes = sorted(score.notes, key=lambda n: n.start)
    calibrated = [n for n in notes if n.source == "vision" and n.visual_evidence != "range" and n.fret]
    starts = [n.start for n in calibrated]
    for note in notes:
        if note.technique == "dead" or note.locked or note.source != "audio" or not note.string:
            continue
        if section and not section[0] <= note.start < section[1]:
            continue
        # A silhouette is less specific than a passage already bounded by
        # calibrated contacts. Keep a playable passing note within that reach.
        j = bisect_left(starts, note.start)
        if note.fret and 0 < j < len(starts) and starts[j] - starts[j - 1] <= 0.45:
            reach = (calibrated[j - 1].fret, note.fret, calibrated[j].fret)
            if max(reach) - min(reach) <= 4:
                continue
        sample = _at(note.start + score.video_offset, track, times)
        if not sample:
            continue
        if group:
            prev, anchor = group[-1]
            if (
                sample.shot != anchor.shot
                or note.start - prev.start > 0.75
                or abs(sample.center - anchor.center) > 3
            ):
                yield group
                group = []
        group.append((note, sample))
    if group:
        yield group


def _octave_options(score, group, preferences):
    """Allow both notes of a repeated shape to move into the observed reach."""
    from collections import defaultdict

    strokes = defaultdict(list)
    for note, sample in group:
        strokes[note.beat].append((note, sample))
    supported = []
    for entries in strokes.values():
        if not 2 <= len(entries) <= 3:
            continue
        ordered = sorted(entries, key=lambda pair: pair[0].pitch)
        for (a, left), (b, right) in itertools.pairwise(ordered):
            if b.pitch - a.pitch != 12 or abs(a.start - b.start) > 0.095:
                continue
            center = (left.center + right.center) / 2 - score.capo
            for low in score.positions(a.pitch):
                high = low.string - 2
                if high < 1 or not low.fret:
                    continue
                fret = b.pitch - score.tuning[high - 1] - score.capo
                if not (0 <= fret - low.fret <= 4 and fret + score.capo <= 24):
                    continue
                if max(abs(low.fret - center), abs(fret - center)) <= 2:
                    supported.append((a, b, low.string, high))
    if len({a.beat for a, *_ in supported}) < 2:
        return
    for a, b, low, high in supported:
        for note, string in ((a, low), (b, high)):
            if note.string != string:
                options = preferences.setdefault(note.id, {note.string: 0.0})
                options[string] = min(options.get(string, 0.0), -2.5)


def refine(score: Score, track: list[Sample], section=None):
    """Jointly solve supported attacks. Every note can still keep its old string."""
    preferences = {}
    for group in _runs(score, track, section):
        if len({n.beat for n, p in group}) < 3 or len({p.time for n, p in group}) < 3:
            continue
        # A short melodic step between two unambiguous positions on one
        # string can stay on it even when two frets are equally near the hand.
        anchors = []
        for note, sample in group:
            close = [
                p.string
                for p in score.positions(note.pitch)
                if p.fret and abs(p.fret + score.capo - sample.center) <= 1.5
            ]
            anchors.append(close[0] if len(close) == 1 else None)
        for i, (note, sample) in enumerate(group):
            bridge = None
            if (
                0 < i < len(group) - 1
                and anchors[i - 1] == anchors[i + 1]
                and all(
                    0 < abs(group[j][0].start - note.start) <= 0.32
                    and 0 < abs(group[j][0].pitch - note.pitch) <= 3
                    and group[j][0].beat != note.beat
                    for j in (i - 1, i + 1)
                )
            ):
                bridge = anchors[i - 1]
            center = sample.center - score.capo
            if center <= 0:
                continue
            if note.fret == 0 and (
                center < 6 or (note.string_scores and note.string_scores[note.string - 1] > 0.7)
            ):
                continue
            old = abs(note.fret - center) if note.fret else 3.25
            if old <= 1.75:
                continue
            options = {note.string: 0.0}
            for pos in score.positions(note.pitch):
                distance = abs(pos.fret - center)
                gain = old - distance
                if pos.string == bridge and distance <= old:
                    gain += 1
                if pos.string != note.string and pos.fret and distance <= 2.75 and gain >= 0.75:
                    options[pos.string] = -1.7 * min(4, gain)
            if len(options) > 1:
                preferences[note.id] = options
        _octave_options(score, group, preferences)
    if not preferences:
        return 0
    trial = score.model_copy(deep=True)
    for n in trial.notes:
        if n.id not in preferences:
            n.locked = True
    assign(trial, preferences=preferences, allowed_strings={k: set(v) for k, v in preferences.items()})
    # Do not partially apply swaps if pruning lost a valid assignment.
    if any(a.string and not b.string for a, b in zip(score.notes, trial.notes)):
        return 0
    changed = 0
    for old, new in zip(score.notes, trial.notes):
        if old.string != new.string:
            old.string, old.fret = new.string, new.fret
            old.source, old.visual_evidence = "vision", "range"
            changed += 1
    return changed


def _confirmed_corners(video):
    """Only auto-start the fingertip tracker on a repeatable full-board fit."""
    from .calibration import detect_board

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or not 1 <= fps <= 240:
            return None
        step = max(1, round(fps / 15))
        corners = None
        for i in range(3 * step + 1):
            if not cap.grab():
                return None
            if i not in (0, 2 * step, 3 * step):
                continue
            ok, frame = cap.retrieve()
            found = detect_board(frame) if ok else None
            if not found:
                return None
            points = np.asarray(found["corners"]) * [frame.shape[1] - 1, frame.shape[0] - 1]
            if i == 0:
                corners = found["corners"]
                reference = points
                width = np.linalg.norm(points[1] - points[2])
            elif np.linalg.norm(points - reference, axis=1).max() > 0.4 * width:
                return None
        return corners
    finally:
        cap.release()


def apply_automatic(score, video, *, section=None, progress=None):
    from .vision import apply_visual

    lo, hi = section or (0, score.duration)
    start = max(0, lo + score.video_offset - 0.55)
    end = hi + score.video_offset + 0.55
    if end <= start or not score.notes:
        return 0, 0, 0
    corners = _confirmed_corners(video)
    supported = apply_visual(score, video, corners, section=section) if corners else 0
    track = track_positions(_frames(video, start, end, progress))
    return supported, len(track), refine(score, track, section)
