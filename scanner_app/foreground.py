"""Measured foreground surface, separated from the learned room map."""
from collections import deque
from dataclasses import dataclass
from .geometry import SONAR_HALF_ANGLE_DEG
from .protocol import SonarState

import numpy as np


@dataclass
class _Patch:
    candidates: np.ndarray
    confirmed: np.ndarray
    at: float
    sample: int
    near_wall: np.ndarray
    misses: np.ndarray


class ForegroundCloud:
    """Repeat coherent measurements; remove old points when a fresh ray
    passes through their previous position and returns farther away.
    """
    def __init__(self):
        self.recent = deque(maxlen=12)
        self.patches: dict[tuple[int, int], _Patch] = {}
        self.last_sample = None

    def clear(self):
        self.patches.clear()
        self.recent.clear()
        self.last_sample = None

    @staticmethod
    def _ray_evidence(points, scan):
        if not len(points):
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
        rays = scan.points[scan.valid] - scan.origin
        lengths = np.linalg.norm(rays, axis=1)
        if not len(lengths):
            return np.zeros(len(points), dtype=bool), np.zeros(len(points), dtype=bool)
        relative = points - scan.origin
        distance = np.linalg.norm(relative, axis=1)
        unit = relative / np.maximum(distance[:, None], 1e-6)
        cos_angle = unit @ (rays / lengths[:, None]).T
        # The nearest measured zone, not any farther ray at the edge of a cell.
        index = cos_angle.argmax(axis=1)
        rows = np.arange(len(points))
        aligned = cos_angle[rows, index] >= np.cos(np.radians(3.0))
        guard = np.maximum(.018, .035 * distance)
        delta = lengths[index] - distance
        return aligned & (delta > guard), aligned & (np.abs(delta) <= guard)

    def _carve(self, scan):
        for patch in self.patches.values():
            if len(patch.candidates):
                patch.candidates = patch.candidates[~self._ray_evidence(patch.candidates, scan)[0]]
            if not len(patch.confirmed):
                continue
            free, hit = self._ray_evidence(patch.confirmed, scan)
            patch.misses[hit] = 0
            patch.misses[free] += 1
            keep = patch.misses < np.where(patch.near_wall, 3, 1)
            patch.confirmed = patch.confirmed[keep]
            patch.near_wall = patch.near_wall[keep]
            patch.misses = patch.misses[keep]

    def sparse_support(self, frame, scan, mask, dense, now, fresh_echo):
        """One distant surface may cover just one cell in each 8x8 image.
        Corroborate across physical rays, never by repeating a cached packet.
        """
        accepted = np.zeros_like(mask)
        if self.last_sample == frame.time_us:
            return accepted
        slots = np.flatnonzero(mask & ~dense & (scan.depth >= .70))
        if not len(slots):
            return accepted
        points = scan.points.reshape(-1, 3)[slots]
        d = np.linalg.norm(points - scan.origin, axis=1)
        echo = np.zeros(len(slots), dtype=bool)
        sonar = scan.sonar
        if fresh_echo and sonar is not None and sonar.state == SonarState.ECHO:
            relative = points - sonar.origin
            ranges = np.linalg.norm(relative, axis=1)
            aimed = relative @ sonar.direction >= ranges*np.cos(np.radians(SONAR_HALF_ANGLE_DEG))
            echo = aimed & (np.abs(ranges-sonar.distance) <= np.minimum(.12,.025+.04*ranges))
            if echo.sum() > 1:
                echo[:] = False
        votes = np.zeros(len(slots), dtype=bool)
        for stamp, us, yaw, pitch, cells, xyz, prev_echo in self.recent:
            if not (0 < frame.time_us-us <= 1_500_000 and 0 <= now-stamp <= 1.5):
                continue
            delta = np.linalg.norm(points[:,None,:] - xyz[None,:,:], axis=2)
            close = delta <= np.minimum(.18, .018 + .065*d[:,None])
            distinct = abs(frame.yaw-yaw) >= 1.5 or abs(frame.pitch-pitch) >= 1.5
            different_ray = distinct & (slots[:,None] != cells[None,:])
            corroborated = echo[:,None] & prev_echo[None,:]
            votes |= np.any(close & (different_ray | corroborated), axis=1)
        self.recent.append((now, frame.time_us, frame.yaw, frame.pitch, slots, points, echo))
        accepted.flat[slots[votes]] = True
        return accepted

    def update(self, frame, scan, mask, strong, now, spatial, near_wall=None, repeated=None):
        key = (round(frame.pitch * 100), round(frame.steps / 32))
        if not np.any(scan.valid) or self.last_sample == frame.time_us:
            return
        self.last_sample = frame.time_us
        self._expire(now, 100.0 if spatial else 15.0)
        if spatial:
            self._carve(scan)
        candidates = scan.points[mask & strong]
        measured = scan.points[mask]
        wall = (np.zeros(len(measured), dtype=bool) if near_wall is None
                else near_wall[mask])
        prior = []
        for offset in range(-2, 3):
            patch = self.patches.get((key[0], key[1] + offset))
            if patch is not None and len(patch.candidates):
                prior.append(patch.candidates)
        accepted = np.zeros(len(measured), dtype=bool)
        if len(measured) and prior:
            earlier = np.vstack(prior)
            distance = np.linalg.norm(measured - scan.origin, axis=1)
            tolerance = np.minimum(.14, .012 + .055 * distance)
            close = np.linalg.norm(measured[:, None] - earlier[None, :], axis=2)
            accepted = np.any(close <= tolerance[:, None], axis=1)
        if repeated is not None:
            accepted |= repeated[mask]
        confirmed, wall = measured[accepted], wall[accepted]
        misses = np.zeros(len(confirmed), dtype=np.int16)
        previous = self.patches.get(key)
        # Keep points with no conclusive new observation, including ambiguous
        # near-wall points awaiting three free-space confirmations.
        if spatial and previous is not None and len(previous.confirmed):
            if len(confirmed):
                distances = np.linalg.norm(previous.confirmed[:, None] - confirmed[None, :], axis=2)
                keep = np.min(distances, axis=1) > .018
            else:
                keep = np.ones(len(previous.confirmed), dtype=bool)
            confirmed = np.vstack((confirmed, previous.confirmed[keep]))
            wall = np.concatenate((wall, previous.near_wall[keep]))
            misses = np.concatenate((misses, previous.misses[keep]))
        # Don't refresh the expiration of an entirely unobserved old patch.
        stamp = now if np.any(accepted) or len(candidates) else (previous.at if previous else now)
        self.patches[key] = _Patch(candidates, confirmed, stamp, frame.time_us, wall, misses)

    def _expire(self, now, lifetime):
        for key in list(self.patches):
            if now - self.patches[key].at > lifetime:
                del self.patches[key]

    def points(self, now, spatial, voxel):
        self._expire(now, 100.0 if spatial else 15.0)
        patches = [patch.confirmed for patch in self.patches.values() if len(patch.confirmed)]
        if not patches:
            return np.empty((0, 3))
        points = np.vstack(patches)
        # Radar is a projection: don't draw stacked samples at the same XY.
        coords = points if spatial else points[:, :2]
        _, indices = np.unique(np.floor(coords / (max(.004, voxel * .5) if spatial
                                                   else max(.008, voxel))).astype(int),
                               axis=0, return_index=True)
        return points[indices]
