"""Recover a calibrated board after optical flow has lost it."""

import cv2
import numpy as np


def _patches(gray, corners):
    # Compare independent regions. A hand may cover part of the neck, but
    # periodic fret lines alone should not validate a different instrument.
    target = np.float32([[0, 0], [319, 0], [319, 39], [0, 39]])
    matrix = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), target)
    rect = cv2.warpPerspective(gray, matrix, (320, 40)).astype(np.float32)
    patches = rect.reshape(40, 8, 40).transpose(1, 0, 2).reshape(8, -1)
    patches -= patches.mean(axis=1, keepdims=True)
    return patches / np.maximum(1, np.linalg.norm(patches, axis=1, keepdims=True))


def same_board(previous, corners, current, tracked):
    """Repetitive wires can survive a cut even when the neck has changed."""
    similarity = (_patches(previous, corners) * _patches(current, tracked)).sum(axis=1)
    return (similarity > 0.72).sum() >= 4


class BoardReference:
    """Re-register the user's actual corners, not a guessed nut or string order."""

    def __init__(self, gray, corners):
        self.corners = np.asarray(corners, dtype=np.float32)
        self.patches = _patches(gray, self.corners)
        self.detector = cv2.SIFT_create(contrastThreshold=0.025)
        # Bound the scale-space memory needed for high-resolution videos.
        self.scale = min(1.0, 1600 / max(gray.shape))
        small = self._resize(gray)
        mask = np.zeros(small.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(self.corners * self.scale).astype(np.int32), 255)
        self.points, self.features = self.detector.detectAndCompute(small, mask)

    def _resize(self, gray):
        if self.scale == 1:
            return gray
        return cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def matches(self, gray, board, *, strict=False):
        similarity = (_patches(gray, board) * self.patches).sum(axis=1)
        # Different takes can show the same neck but a changed nut/capo area.
        # Without a match at the user's reference end, abstain from recovery.
        if similarity[0] < 0.62:
            return False
        if strict:
            return (similarity > 0.9).sum() >= 5
        return (similarity > 0.72).sum() >= 4

    def locate(self, gray):
        if len(self.points) < 12:
            return None
        keypoints, features = self.detector.detectAndCompute(self._resize(gray), None)
        if len(keypoints) < 12:
            return None
        matches = cv2.BFMatcher().knnMatch(self.features, features, k=2)
        # Reject ambiguous matches to neighbouring frets and duplicate targets.
        unique = {}
        for best, second in matches:
            if best.distance < 0.73 * second.distance:
                unique.setdefault(best.trainIdx, best.queryIdx)
        if len(unique) < 12:
            return None
        src = np.float32([self.points[j].pt for j in unique.values()]) / self.scale
        dst = np.float32([keypoints[j].pt for j in unique]) / self.scale
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
        if matrix is None or inliers is None or inliers.sum() < 10 or inliers.mean() < 0.4:
            return None
        # A moving hand can spoil the match ratio. Accept such cases only if
        # many features and most of the rectified texture still agree.
        strict = inliers.mean() < 0.55
        if strict and inliers.sum() < 18:
            return None
        # Localised inliers (notably on the hand) cannot locate the whole neck.
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        transform = cv2.getPerspectiveTransform(self.corners, unit)
        local = cv2.perspectiveTransform(src[inliers.ravel() != 0, None], transform)[:, 0]
        # Trim isolated matches on the two end wires before measuring coverage.
        extent = np.ptp(np.quantile(local, [0.05, 0.95], axis=0), axis=0)
        if extent[0] < 0.55 or extent[1] < 0.4:
            return None
        board = cv2.perspectiveTransform(self.corners[None], matrix)[0]
        h, w = gray.shape
        if (
            not np.isfinite(board).all()
            or np.any(board < 0)
            or np.any(board > [w - 1, h - 1])
            or not cv2.isContourConvex(board)
        ):
            return None
        # Preserve orientation, reject implausible changes of scale and taper.
        ratio = cv2.contourArea(board, oriented=True) / cv2.contourArea(self.corners, oriented=True)
        if not 0.45 < ratio < 2.2:
            return None
        edges = np.roll(board, -1, axis=0) - board
        old_edges = np.roll(self.corners, -1, axis=0) - self.corners
        scales = np.linalg.norm(edges, axis=1) / np.linalg.norm(old_edges, axis=1)
        if scales.max() > 1.45 * scales.min():
            return None
        return board if self.matches(gray, board, strict=strict) else None


class BoardTracker:
    """Keep short flow retries cheap, then require two frames to resume voting."""

    def __init__(self, gray, board, fps, flow):
        self.gray, self.board, self.flow = gray, board, flow
        self.step = max(1, int(fps / 8))
        self.retry = max(1, int(fps * 0.2))
        self.trusted = self.attempts = self.epoch = 0
        self.reference = self.pending = None
        self.next_search = 0

    def next_frame(self, current):
        if self.reference is not None and self.pending is None:
            return self.next_search
        return current + (1 if current != self.trusted else self.step)

    @property
    def expired(self):
        return self.attempts >= 12 and self.pending is None

    def update(self, gray, number):
        if gray.shape != self.gray.shape:
            # The original calibration cannot be safely reused after a format change.
            self.attempts, self.pending = 12, None
            return
        if self.reference is None:
            tracked = self.flow(self.gray, gray, self.board)
            if tracked is not None:
                self.gray, self.board, self.trusted = gray, tracked, number
                return
            if number - self.trusted < self.retry:
                return
            self.reference = BoardReference(self.gray, self.board)
        if self.pending is not None:
            previous, candidate = self.pending
            self.pending = None
            tracked = self.flow(previous, gray, candidate)
            if tracked is not None and self.reference.matches(gray, tracked):
                self.gray, self.board, self.trusted = gray, tracked, number
                self.reference, self.attempts = None, 0
                self.epoch += 1
                return
        if number >= self.next_search and not self.expired:
            self.attempts += 1
            self.next_search = number + self.retry
            candidate = self.reference.locate(gray)
            if candidate is not None:
                self.pending = gray, candidate
