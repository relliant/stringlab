"""Conservative video evidence for fretted notes.

Calibration corners are the physical reference and end fret wires, from high
E to low E. MediaPipe Hands is optional; without it no notes are changed.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..domain.score import Score
from .finger_tracks import FingerTracks, HandFrame, finger_evidence
from .hand_path import phrase_positions as _phrase_positions
from .neck_recovery import BoardTracker, same_board
from .vision_alignment import align

__all__ = ["align", "apply_visual"]


def _warning(score: Score, text: str) -> None:
    if text not in score.warnings and len(score.warnings) < 100:
        score.warnings.append(text)


def _calibration(corners, reference_fret, span):
    pts = np.asarray(corners, dtype=np.float32)
    if (
        pts.shape != (4, 2)
        or not np.isfinite(pts).all()
        or np.any(pts < 0)
        or np.any(pts > 1)
        or not isinstance(reference_fret, int)
        or not isinstance(span, int)
        or reference_fret < 0
        or span <= 0
        or reference_fret + span > 24
    ):
        raise ValueError("指板校准点或品位范围无效")
    contour = pts.reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour) or abs(cv2.contourArea(contour)) < 0.002:
        raise ValueError("指板校准区域必须是有效的凸四边形")
    return pts


def _track(previous, current, corners):
    """Track textured board points with forward/backward optical flow."""
    mask = np.zeros(previous.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(previous, 160, 0.01, 5, mask=mask)
    if points is None or len(points) < 12:
        return None
    forward, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if forward is None or status is None:
        return None
    backward, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
    if backward is None or reverse is None:
        return None
    good = (
        (status.ravel() != 0)
        & (reverse.ravel() != 0)
        & (np.linalg.norm(points[:, 0] - backward[:, 0], axis=1) < 1.5)
    )
    src, dst = points[good, 0], forward[good, 0]
    if len(src) < 12 or len(src) < len(points) * 0.35:
        return None
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
    if matrix is None or inliers is None or inliers.sum() < 10 or inliers.mean() < 0.65:
        return None
    # Do not extrapolate from a single visible patch of the board.
    board = cv2.getPerspectiveTransform(
        corners.astype(np.float32), np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    )
    local = cv2.perspectiveTransform(src[inliers.ravel().astype(bool), None, :], board)[:, 0]
    if np.ptp(local[:, 0]) < 0.45 or np.ptp(local[:, 1]) < 0.4:
        return None
    new = cv2.perspectiveTransform(corners[None, :, :].astype(np.float32), matrix)[0]
    old_area = cv2.contourArea(corners.astype(np.float32), oriented=True)
    area = cv2.contourArea(new, oriented=True)
    h, w = current.shape
    if (
        not np.isfinite(new).all()
        or not cv2.isContourConvex(new.reshape(-1, 1, 2))
        or not 0.6 < area / old_area < 1.6
        or np.any(new[:, 0] < 0)
        or np.any(new[:, 0] >= w)
        or np.any(new[:, 1] < 0)
        or np.any(new[:, 1] >= h)
        or not same_board(previous, corners, current, new)
    ):
        return None
    return new


def _tips(hands, frame):
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    output = []
    for hand in result.multi_hand_landmarks or []:
        for index in (8, 12, 16, 20):
            p = hand.landmark[index]
            output.append((p.x * frame.shape[1], p.y * frame.shape[0]))
    return output


def _positions(tips, corners, reference_fret, span, capo):
    """Map tips near a string and inside a fret cell to physical positions."""
    if not tips:
        return set()
    target = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    points = cv2.perspectiveTransform(np.asarray(tips, np.float32).reshape(-1, 1, 2), transform)[:, 0]
    # Fret-wire spacing follows equal temperament, not equal-width cells.
    wires = (1 - 2 ** (-np.arange(span + 1) / 12)) / (1 - 2 ** (-span / 12))
    positions = set()
    for x, y in points:
        if not (0 < x < 1 and 0 <= y <= 1):
            continue
        string_index = round(float(y) * 5)
        if abs(y * 5 - string_index) > 0.22:
            continue
        cell = int(np.searchsorted(wires, x, side="right") - 1)
        fraction = (x - wires[cell]) / (wires[cell + 1] - wires[cell])
        if not 0.15 <= fraction <= 0.92:
            continue
        fret = reference_fret + cell + 1 - capo
        if 1 <= fret <= 24 - capo:
            positions.add((string_index + 1, fret))
    return positions


def _hand_range(tips, corners, reference_fret, span, capo):
    """Estimate a fret range even when finger-to-string alignment is uncertain."""
    if not tips:
        return None
    target = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    points = cv2.perspectiveTransform(np.asarray(tips, np.float32).reshape(-1, 1, 2), transform)[:, 0]
    frets = []
    for x, y in points:
        if 0 < x < 1 and -0.1 <= y <= 1.1:
            cell = int(np.ceil(-12 * np.log2(1 - x * (1 - 2 ** (-span / 12)))))
            fret = reference_fret + cell - capo
            if 1 <= fret <= 24 - capo:
                frets.append(fret)
    if len(frets) < 2 or max(frets) - min(frets) > 4:
        return None
    # Never extrapolate beyond the manually calibrated fret interval.
    first = max(1, reference_fret + 1 - capo, min(frets) - 1)
    return first, min(reference_fret + span - capo, max(frets) + 1)


def _consensus(score, note, observations):
    """Use two independent frames. Never infer an open string from a hand location."""
    legal = {(p.string, p.fret) for p in score.positions(note.pitch)}
    exact, region = Counter(), Counter()
    for positions, bounds in observations:
        matches = legal & positions
        if len(matches) == 1:
            exact.update(matches)
        if bounds:
            local = {pos for pos in legal if bounds[0] <= pos[1] <= bounds[1]}
            if len(local) == 1:
                region.update(local)
    if exact:
        position, votes = exact.most_common(1)[0]
        if votes >= 2:
            return (*position, "tip")
        # Fast passages can show the correct string for just one frame. Require
        # two frames with just one playable fret in range, no competing tip,
        # and a separate nearby attack with a strong fingertip match below.
        if len(exact) == 1 and region[position] >= 2 and note.fret != 0:
            return (*position, "context")
        return None
    if region:
        (string, fret), votes = region.most_common(1)[0]
        # A nearby finger is weaker evidence than a fingertip on the string.
        # Require independent acoustic support before moving a note.
        scores = note.string_scores
        if votes >= 2 and scores and scores[string - 1] >= max(0.25, 0.65 * max(scores)):
            return string, fret, "hand"
    return None


class _Reservations:
    """Dynamic interval index, storing maximum end per start time and string."""

    def __init__(self, notes):
        self.starts = sorted({n.beat for n in notes})
        self.size = 1
        while self.size < len(self.starts):
            self.size *= 2
        self.trees = {s: np.zeros(self.size * 2) for s in range(1, 7)}
        self.leaves = defaultdict(dict)
        for i, note in enumerate(notes):
            if note.string is not None:
                self.update(note.string, note.beat, note.beat + note.length, i, True)

    def update(self, string, start, end, index, add):
        pos = bisect_left(self.starts, start)
        entries = self.leaves[(string, pos)]
        if add:
            entries[index] = end
        else:
            del entries[index]
        tree = self.trees[string]
        node = self.size + pos
        tree[node] = max(entries.values(), default=0.0)
        while node > 1:
            node //= 2
            tree[node] = max(tree[node * 2], tree[node * 2 + 1])

    def overlaps(self, string, start, end):
        # Query maximum ending time among notes starting before end.
        left, right = self.size, self.size + bisect_left(self.starts, end)
        tree = self.trees[string]
        while left < right:
            if left & 1:
                if tree[left] > start:
                    return True
                left += 1
            if right & 1:
                right -= 1
                if tree[right] > start:
                    return True
            left //= 2
            right //= 2
        return False


def _apply_observations(score: Score, observations, held=None) -> int:
    groups = defaultdict(dict)
    anchors = defaultdict(list)
    pending = {}
    for i, frames in observations.items():
        n = score.notes[i]
        if n.technique == "dead" or n.locked or n.source == "manual":
            continue
        proposal = _consensus(score, n, frames)
        if not proposal:
            continue
        if proposal[2] == "context":
            pending[i] = proposal
            continue
        if proposal[2] == "tip":
            anchors[proposal[1]].append(n.start)
        groups[n.beat][i] = proposal
    for times in anchors.values():
        times.sort()
    for i, proposal in pending.items():
        n = score.notes[i]
        for fret, times in anchors.items():
            # Only direct matches can corroborate another note. Do not reuse
            # the same attack frames or propagate support from a weak match.
            left = bisect_left(times, n.start - 0.6)
            right = bisect_left(times, n.start + 0.1)
            if not (
                (left < len(times) and times[left] <= n.start - 0.1)
                or (right < len(times) and times[right] <= n.start + 0.6)
            ):
                continue
            shared = sum(
                b is not None and b[0] <= fret <= b[1] and b[0] <= proposal[1] <= b[1]
                for _, b in observations[i]
            )
            if shared >= 2:
                groups[n.beat][i] = proposal
                break
    for i, proposal in _phrase_positions(score, observations, groups, held).items():
        groups[score.notes[i].beat][i] = proposal
    occupied = _Reservations(score.notes)
    supported = 0
    for start, proposals in sorted(groups.items()):
        # Release only this chord's proposed positions. Earlier sustains and
        # future attacks, including notes outside the selection, stay reserved.
        for i in proposals:
            n = score.notes[i]
            if n.string is not None:
                occupied.update(n.string, start, start + n.length, i, False)
        # At most 64 sets of occupied strings. Optimize the chord as a whole
        # so a swap is possible without displacing notes lacking evidence.
        states = {0: (0, 0, ())}
        for i, (target, _, evidence) in proposals.items():
            n = score.notes[i]
            choices = [(n.string, False)]
            if not occupied.overlaps(target, start, start + n.length):
                choices.append((target, True))
            following = {}
            for mask, (tips, hands, accepted) in states.items():
                for string, use in choices:
                    bit = 1 << (string - 1) if string else 0
                    if mask & bit:
                        continue
                    value = (
                        tips + (use and evidence == "tip"),
                        hands + (use and evidence != "tip") * (1 if evidence == "phrase" else 7),
                        (*accepted, i) if use else accepted,
                    )
                    key = mask | bit
                    if key not in following or value[:2] > following[key][:2]:
                        following[key] = value
            states = following
        _, _, accepted = max(states.values(), key=lambda v: v[:2], default=(0, 0, ()))
        for i, (string, fret, evidence) in proposals.items():
            n = score.notes[i]
            if i in accepted:
                n.string, n.fret, n.source, n.visual_evidence = string, fret, "vision", evidence
                supported += 1
            if n.string is not None:
                occupied.update(n.string, start, start + n.length, i, True)
    return supported


def _sample(hands, frame, board, fingers, time, reference_fret, span, capo):
    selected = fingers.select(_tips(hands, frame), board, time)
    if selected is None:
        return None
    tips, points = selected
    geometry = board, reference_fret, span, capo
    hits = tuple(next(iter(_positions([tip], *geometry)), None) for tip in tips)
    return HandFrame(time, fingers.track, points, hits, _hand_range(tips, *geometry))


def _apply_tracks(score, tracks, fps):
    # Do not pool anchors, hand ranges or phrase priors across a lost board.
    supported = 0
    for notes in tracks.values():
        observations, held = {}, {}
        for i, samples in notes.items():
            note = score.notes[i]
            if note.technique == "dead":
                continue
            attack_end = round((note.start + score.video_offset + 0.08) * fps) / fps
            legal = {(p.string, p.fret) for p in score.positions(note.pitch)}
            frames, proximity = finger_evidence(samples, legal, attack_end)
            if frames:
                observations[i], held[i] = frames, proximity
        if observations:
            supported += _apply_observations(score, observations, held)
    return supported


def apply_visual(
    score: Score,
    video: Path,
    corners: list[list[float]],
    reference_fret: int = 0,
    span: int = 12,
    *,
    section: tuple[float, float] | None = None,
) -> int:
    """Return the count of notes supported by multiple frames near their attacks.

    Frames use score.video_offset (video time minus audio time). Calibration is
    at video time zero. Recovery must match the last trusted neck texture.
    Open strings and the degree of finger pressure cannot be observed reliably.
    """
    calibrated = _calibration(corners, reference_fret, span)
    try:
        import mediapipe as mp

        hands_class = mp.solutions.hands.Hands
    except (ImportError, AttributeError):
        _warning(score, "未安装兼容的 MediaPipe Hands，视觉辅助已跳过。")
        return 0

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频: {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("视频帧率无效")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("无法读取视频首帧")
        h, w = frame.shape[:2]
        board = calibrated * np.array([w - 1, h - 1], np.float32)
        previous = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # De-duplicate rounded frame numbers on low-fps videos. A single frame
        # must never contribute two votes, even for a very short note.
        events = sorted(
            {
                (round((n.start + score.video_offset + delay) * fps), i)
                for i, n in enumerate(score.notes)
                if not n.locked
                and n.technique != "dead"
                and n.source == "audio"
                and n.start + score.video_offset >= 0
                and (section is None or section[0] <= n.start < section[1])
                for delay in (0, 0.04, 0.08, 0.14, 0.22)
                if n.start + delay < n.end
                and round((n.start + score.video_offset + delay) * fps)
                < (n.end + score.video_offset) * fps
            }
        )
        tracker = BoardTracker(previous, board, fps, _track)
        fingers = FingerTracks(reference_fret, span, score.capo)
        tracks = defaultdict(lambda: defaultdict(list))
        index = frame_no = 0
        lost = False
        with hands_class(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=0.7
        ) as hands:
            while index < len(events):
                target, _ = events[index]
                while frame_no < target:
                    # Retry from the last trusted board for a brief occlusion.
                    # Failed frames never contribute fingertip or hand votes.
                    next_no = min(target, tracker.next_frame(frame_no))
                    for _ in range(next_no - frame_no - 1):
                        if not cap.grab():
                            lost = True
                            break
                    if lost:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        lost = True
                        break
                    frame_no = next_no
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    epoch = tracker.epoch
                    tracker.update(gray, frame_no)
                    if tracker.expired:
                        lost = True
                        break
                    if tracker.epoch != epoch:
                        fingers = FingerTracks(reference_fret, span, score.capo)
                if lost:
                    break
                sample = None
                if tracker.trusted == target:
                    sample = _sample(
                        hands,
                        frame,
                        tracker.board,
                        fingers,
                        target / fps,
                        reference_fret,
                        span,
                        score.capo,
                    )
                while index < len(events) and events[index][0] == target:
                    _, i = events[index]
                    if sample is not None:
                        tracks[tracker.epoch][i].append(sample)
                    index += 1

        supported = _apply_tracks(score, tracks, fps)
        if tracker.epoch:
            _warning(score, "指板跟踪中断后已自动重新定位，中断期间未采集手指证据。")
        if lost or tracker.reference is not None:
            _warning(score, "指板跟踪中断或视频结束，后续音符保留原结果，请重新校准。")
        if supported:
            _warning(score, "视频提供指尖或把位证据，按弦状态及遮挡仍需人工确认。")
        return supported
    finally:
        cap.release()
