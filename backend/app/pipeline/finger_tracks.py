"""Track the fretting hand in calibrated coordinates, independent of hand order."""

from dataclasses import dataclass

import cv2
import numpy as np

Position = tuple[int, int]


@dataclass
class HandFrame:
    time: float
    track: int
    # Indexed by MediaPipe anatomy (index, middle, ring, little finger).
    points: np.ndarray  # continuous relative fret, string
    hits: tuple[Position | None, ...]
    bounds: tuple[int, int] | None


class FingerTracks:
    def __init__(self, reference_fret, span, capo):
        self.origin = reference_fret - capo
        self.span = span
        self.track = 0
        self.last = None
        self.time = -1.0

    def select(self, tips, board, time):
        """Return one hand and its projected tips. Ignore ambiguous crossings."""
        if not tips:
            return None
        transform = cv2.getPerspectiveTransform(board, np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]))
        points = cv2.perspectiveTransform(np.float32(tips).reshape(-1, 1, 2), transform)[:, 0]
        points[:, 0] = self.origin - 12 * np.log2(
            np.maximum(1e-5, 1 - points[:, 0] * (1 - 2 ** (-self.span / 12)))
        )
        points[:, 1] = 1 + 5 * points[:, 1]
        choices = []
        for start in range(0, len(points), 4):
            hand = points[start : start + 4]
            x, y = hand.T
            near = (x > self.origin) & (x < self.origin + self.span) & (y >= 0.25) & (y <= 6.75)
            if not np.isfinite(hand).all() or near.sum() < min(2, len(hand)):
                continue
            # Compare corresponding fingers in fret/string units. One moving
            # finger must not by itself break the identity of a planted hand.
            motion = float("inf")
            if self.last is not None and len(hand) == len(self.last) and 0 < time - self.time <= 0.16:
                motion = float(np.median(np.linalg.norm(hand - self.last, axis=1)))
            choices.append((motion, start, hand))
        if not choices:
            return None
        choices.sort(key=lambda item: item[0])
        motion, start, hand = choices[0]
        if len(choices) > 1 and (motion > 1.4 or choices[1][0] < motion + 0.6):
            self.last = None
            return None
        if motion > 1.4:
            self.track += 1
        self.last, self.time = hand, time
        return tips[start : start + 4], hand


def _near(point, position):
    fret, string = point
    s, f = position
    return f > 0 and f - 1 <= fret <= f + 0.45 and abs(string - s) <= 0.42


def finger_evidence(samples: list[HandFrame], legal: set[Position], attack_end: float):
    """Compress one note's track into attack observations and a weak proximity cue.

    A second direct vote requires the same anatomical finger in consecutive
    observations. Later samples can verify contact but cannot start a new one.
    """
    frames = []
    held = set()
    seen = set()
    confirmed = {}
    for j, first in enumerate(samples):
        if first.time > attack_end or first.track != samples[0].track:
            break
        matches = legal.intersection(first.hits)
        # Preserve all competing positions for the phrase ambiguity check.
        votes = matches - seen if len(matches) == 1 else matches
        frames.append((votes, first.bounds))
        seen.update(matches)
        if j + 1 >= len(samples):
            continue
        second = samples[j + 1]
        if first.track != second.track or not 0 < second.time - first.time <= 0.115:
            continue
        for finger, (a, b) in enumerate(zip(first.points, second.points)):
            if abs(a[0] - b[0]) > 0.5 or abs(a[1] - b[1]) > 0.45:
                continue
            for pos in legal:
                direct = first.hits[finger] == second.hits[finger] == pos
                if not direct and not (_near(a, pos) and _near(b, pos)):
                    continue
                # A visible release or change of hand during a sustain cancels
                # confirmation. Missing late samples add no positive evidence.
                if any(
                    later.time > attack_end
                    and (
                        later.track != first.track
                        or (later.hits[finger] != pos and not _near(later.points[finger], pos))
                    )
                    for later in samples[j + 2 :]
                ):
                    continue
                held.add(pos)
                if direct and matches == {pos} and legal.intersection(second.hits) == {pos}:
                    confirmed[pos] = j
    if len(confirmed) == 1 and len(seen) == 1:
        # Keep only the actual pair, even if another finger hit the same cell
        # earlier. A post-attack frame never adds a hand-range vote.
        pos, j = next(iter(confirmed.items()))
        if j + 1 == len(frames):
            frames.append((set(), None))
        frames = [({pos} if k in (j, j + 1) else set(), b) for k, (_, b) in enumerate(frames)]
    return frames, held
