from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import cos, radians

import numpy as np

from .geometry import Geometry, HALF_SLOPE, RADAR_HALF_SECTOR_DEG, RAYS, RangeProfile, Scan, YAW_TRIM_DEG
from .protocol import Flags, Frame, SonarState
from .silhouette import Surface

POSITIONS_PER_SIDE = 14
STEPS_PER_POSITION = 32
SECTOR_STEPS = POSITIONS_PER_SIDE * STEPS_PER_POSITION
POSITIONS = 2 * POSITIONS_PER_SIDE + 1
CALIBRATION_EDGE_BINS = 3
CALIBRATION_MAX_GAP_BINS = 4


def sector_bins(degrees: int) -> int:
    return (degrees * 4096 + 180 * STEPS_PER_POSITION) // (360 * STEPS_PER_POSITION)


def _slot(steps: int, half_bins: int = POSITIONS_PER_SIDE) -> int:
    return np.clip((steps + half_bins * STEPS_PER_POSITION + STEPS_PER_POSITION // 2) // STEPS_PER_POSITION,
                   0, 2 * half_bins).item()


def _direction_index(direction: int) -> int:
    return int(direction == 1)


class Background:
    def __init__(self, sector: int = RADAR_HALF_SECTOR_DEG) -> None:
        self.sector = sector
        self.half_bins = sector_bins(sector)
        self.positions = 2 * self.half_bins + 1
        shape = (2, self.positions, 8, 8)
        self.depth = np.full(shape, np.nan)
        self.far_depth = np.full(shape, np.nan)
        self.far_votes = np.zeros(shape, dtype=np.uint8)
        self.yaw = np.full(shape[:2], np.nan)
        self.pitch = np.full(shape[:2], np.nan)
        self.revision = 0
        self.calibrated = False

    def compare(self, frame: Frame, scan: Scan, profile: RangeProfile,
                *, table_plane: tuple[np.ndarray, np.ndarray] | None = None, spatial: bool = False) -> tuple[np.ndarray, np.ndarray]:
        direction = _direction_index(frame.direction)
        slot = _slot(frame.steps, self.half_bins)
        values = self.depth[direction]
        reference = values[slot]
        threshold = profile.detection_threshold(scan.depth)
        if self.calibrated:
            # The display range should not require a mug at 1 m to stand
            # 9 cm ahead of the wall merely because the scale is 4 m.
            threshold = np.minimum(threshold, .025 + .032 * scan.depth)
        neighbors = [values[i] for i in (slot - 1, slot + 1) if 0 <= i < self.positions]
        missing = scan.valid & ~np.isfinite(reference)
        if len(neighbors) == 2:
            left, right = neighbors
            agree = missing & (np.abs(left - right) <= 1.5 * threshold)
            reference[agree] = ((left + right) / 2)[agree]
            missing &= ~agree
            if np.any(agree):
                self.revision += 1
        if not self.calibrated and np.any(missing):
            reference[missing] = scan.depth[missing]
            self.revision += 1
        if not np.isfinite(self.yaw[direction, slot]):
            self.yaw[direction, slot] = frame.yaw
            self.pitch[direction, slot] = frame.pitch

        delta = scan.depth - reference
        near = scan.valid & (delta < -threshold)
        # A newly visible surface in previously empty rays is not background.
        if self.calibrated:
            # A hole in the reference is unknown, not evidence of an obstacle.
            # Only compare to a finite neighboring reference if both sides agree.
            if profile.step_radar and not spatial:
                near |= missing & supported(scan, scan.valid & (scan.points[..., 2] > 0.012))
            if not spatial and profile.step_radar:
                near &= scan.points[..., 2] > 0.012
        if table_plane is not None and np.any(near):
            normal, plane_point = table_plane
            observed = scan.points[near]
            measured_height = (observed - plane_point) @ normal
            beam_height = (observed - scan.origin) @ normal
            reference_height = (scan.origin - plane_point) @ normal + beam_height * reference[near] / scan.depth[near]
            on_table = (np.abs(measured_height) <= 0.007) & (np.abs(reference_height) <= 0.011)
            near[near] = ~on_table
        neighbor_match = np.any([np.abs(scan.depth - other) <= 0.85 * threshold
                                 for other in neighbors], axis=0)
        if self.calibrated:
            # At the wall/bed edge the same return can shift by a bin as the
            # motor reverses. Check both sweep directions before calling it new.
            opposite = self.depth[1 - direction]
            alternatives = neighbors + [opposite[i] for i in (slot-1, slot, slot+1)
                                        if 0 <= i < self.positions]
            matched = np.any([np.abs(scan.depth - other) <= threshold
                              for other in alternatives], axis=0)
            near &= ~matched
        strong = near & supported(scan, near)

        if self.calibrated:
            return near, strong

        far = scan.valid & (delta > threshold)
        candidate = self.far_depth[direction, slot]
        votes = self.far_votes[direction, slot]
        repeat = far & (np.abs(scan.depth - candidate) <= 2 * threshold)
        votes[scan.valid & ~far] = 0
        votes[far & ~repeat] = 1
        votes[repeat] = np.minimum(3, votes[repeat] + 1)
        candidate[far] = scan.depth[far]
        replace = far & (votes >= np.where(neighbor_match, 3, 2))
        if np.any(replace):
            reference[replace] += 0.58 * delta[replace]
            self.revision += 1
        return near, strong

    def near_wall(self, frame, scan):
        """Known background less than 18 cm behind this measured surface."""
        ref = self.depth[_direction_index(frame.direction), _slot(frame.steps, self.half_bins)]
        gap = ref - scan.depth
        return np.isfinite(ref) & (gap >= 0) & (gap <= .18)

    def reference_points(self, geometry: Geometry) -> np.ndarray:
        pieces = []
        for direction, slot in zip(*np.nonzero(np.isfinite(self.yaw))):
            yaw = self.yaw[direction, slot] + YAW_TRIM_DEG[1 if direction else -1]
            pitch = self.pitch[direction, slot]
            origin, head = geometry.lidar_pose(yaw, float(pitch) if np.isfinite(pitch) else 0)
            depth = self.depth[direction, slot]
            valid = np.isfinite(depth)
            pieces.append(origin + (depth[valid, None] * RAYS[valid]) @ head.T)
        return np.vstack(pieces) if pieces else np.empty((0, 3))

    def contour(self, geometry: Geometry, profile: RangeProfile) -> np.ndarray:
        points = self.reference_points(geometry)
        if not len(points):
            return points
        radius = np.linalg.norm(points[:, :2], axis=1)
        yaw = np.degrees(np.arctan2(points[:, 0], points[:, 1]))
        inside = (np.abs(yaw) <= self.sector) & (radius <= profile.limit) & (points[:, 2] > 0.025)
        bearings = np.arange(-self.sector, self.sector + 1, 2)
        outline = np.full((len(bearings), 3), np.nan)
        for i, angle in enumerate(bearings):
            nearby = inside & (np.abs(yaw - angle) <= 1.25)
            if np.any(nearby):
                distance = np.percentile(radius[nearby], 45)
                outline[i] = (distance * np.sin(np.radians(angle)),
                              distance * np.cos(np.radians(angle)), 0)
        return outline


class RoomCalibration:
    def __init__(self, after_sweep: int | None = None, sector: int = RADAR_HALF_SECTOR_DEG) -> None:
        self.sweep = after_sweep
        self.background = Background(sector)
        self.half_bins = self.background.half_bins
        self.positions = self.background.positions
        self.complete: set[int] = set()
        self.direction: int | None = None
        self.quality = np.full(self.positions, np.inf)
        self.positions_seen: set[int] = set()
        self.accepting = False

    def update(self, frame: Frame, scan: Scan | None) -> Background | None:
        if frame.sweep != self.sweep:
            self._end_pass()
            if len(self.complete) == 2:
                self.background.calibrated = True
                self.background.revision += 1
                return self.background
            self.sweep = frame.sweep
            self.accepting = bool(frame.flags & Flags.FULL_SWEEP) and frame.direction not in self.complete
            self.direction = frame.direction
            self.quality.fill(np.inf)
            self.positions_seen.clear()
        if not self.accepting:
            return None
        slot = _slot(frame.steps, self.half_bins)
        self.positions_seen.add(slot)
        if scan is None or not np.any(scan.valid):
            return None
        index = (_direction_index(frame.direction), slot)
        distance_to_center = abs(frame.steps - (slot - self.half_bins) * STEPS_PER_POSITION)
        depth = self.background.depth[index]
        if distance_to_center <= self.quality[slot]:
            self.background.yaw[index] = frame.yaw
            self.background.pitch[index] = frame.pitch
            self.quality[slot] = distance_to_center
            depth[scan.valid] = scan.depth[scan.valid]
        else:
            missing = scan.valid & ~np.isfinite(depth)
            depth[missing] = scan.depth[missing]
        return None

    def _end_pass(self) -> None:
        if not self.accepting or self.direction is None:
            return
        index = _direction_index(self.direction)
        covered = sorted(self.positions_seen)
        full_coverage = (
            bool(covered) and covered[0] <= CALIBRATION_EDGE_BINS
            and covered[-1] >= self.positions - 1 - CALIBRATION_EDGE_BINS
            and all(right - left <= CALIBRATION_MAX_GAP_BINS for left, right in zip(covered, covered[1:]))
        )
        if full_coverage and np.count_nonzero(np.isfinite(self.background.yaw[index])) >= min(6, max(3, self.half_bins)):
            self.complete.add(self.direction)
        else:
            self.background.depth[index].fill(np.nan)
            self.background.yaw[index].fill(np.nan)
            self.background.pitch[index].fill(np.nan)


class SpatialCalibration:
    """Capture only complete passes, keyed by elevation and sweep direction."""
    PITCHES = {-500, 0, 500, 1000, 1500, 2000}

    def __init__(self, sector, after_sweep, *, spatial, sonar):
        self.sector = sector
        self.spatial = spatial
        self.sonar = sonar
        self.half = sector_bins(sector)
        self.sweep = after_sweep
        self.complete = set()
        self.references = {}
        self.echoes = {}
        self.echo_points = {}
        self.key = None
        self.slots = {}
        self.accepting = False

    @property
    def total(self):
        return 6 if self.spatial else 2

    def _finish(self):
        if not self.accepting or not self.slots:
            return
        slots = sorted(self.slots)
        if (slots[0] > CALIBRATION_EDGE_BINS or
                slots[-1] < 2*self.half-CALIBRATION_EDGE_BINS or
                any(b-a > CALIBRATION_MAX_GAP_BINS for a,b in zip(slots,slots[1:])) or
                len(slots) < min(6, max(3,self.half))):
            return
        pitch, direction = self.key
        if self.sonar:
            self.echoes[self.key] = {slot: value[0] for slot, (_,value) in self.slots.items()}
            self.echo_points[self.key] = [value[1] for _,value in self.slots.values() if value[1] is not None]
        else:
            background = self.references.setdefault(pitch, Background(self.sector))
            idx = _direction_index(direction)
            for slot, (_, (frame, scan)) in self.slots.items():
                background.depth[idx,slot,scan.valid] = scan.depth[scan.valid]
                background.yaw[idx,slot] = frame.yaw
                background.pitch[idx,slot] = frame.pitch
            # 3D firmware alternates elevation at every reversal; each layer
            # normally has just one direction. Use that reference as fallback.
            other = 1-idx
            if not np.isfinite(background.yaw[other]).any():
                background.depth[other] = background.depth[idx].copy()
                background.yaw[other] = background.yaw[idx].copy()
                background.pitch[other] = background.pitch[idx].copy()
            background.calibrated = True
            background.revision += 1
        self.complete.add(pitch if self.spatial else direction)

    def update(self, frame, scan):
        # A reversal may publish settling frames at the previous elevation.
        # Start a new slice only once its pose is usable.
        if not frame.pose_valid:
            return False
        if frame.sweep != self.sweep:
            self._finish()
            if len(self.complete) >= self.total:
                return True
            self.sweep = frame.sweep
            pitch = round(frame.pitch*100) if self.spatial else 0
            self.key = (pitch, frame.direction)
            self.accepting = bool(frame.flags & Flags.FULL_SWEEP) and (
                pitch in self.PITCHES if self.spatial else True)
            self.slots = {}
        if not self.accepting or not frame.pose_valid:
            return False
        if self.spatial and round(frame.pitch*100) != self.key[0]:
            return False
        if self.sonar:
            if scan.sonar is None or not frame.flags & Flags.SONAR_SAME_SWEEP:
                return False
            if abs(frame.sonar_yaw-frame.yaw)>1.85 or abs(frame.sonar_pitch-frame.pitch)>0.5:
                return False
            if frame.sonar_state == SonarState.TIMEOUT and frame.flags & Flags.ECHO_HIGH:
                return False
            value = (scan.sonar.distance, scan.sonar.point) if frame.sonar_state == SonarState.ECHO else (float("inf"), None)
        else:
            if not np.any(scan.valid):
                return False
            value = (frame, scan)
        slot = _slot(frame.steps, self.half)
        quality = abs(frame.steps - (slot-self.half)*STEPS_PER_POSITION)
        if slot not in self.slots or quality <= self.slots[slot][0]:
            self.slots[slot] = (quality, value)
        return False

    def points(self):
        points = [p for layer in self.echo_points.values() for p in layer]
        return np.asarray(points, dtype=float).reshape(-1,3)

    def foreground_echo(self, frame, scan, profile):
        if scan.sonar is None or frame.sonar_state != SonarState.ECHO:
            return False
        pitch = round(frame.sonar_pitch*100) if self.spatial else 0
        slot = _slot(round(frame.sonar_yaw*4096/360), self.half)
        ref = self.echoes.get((pitch,frame.direction), {})
        if not ref and self.spatial:
            ref = self.echoes.get((pitch,-frame.direction), {})
        if slot not in ref:
            return False
        d = scan.sonar.distance
        threshold = max(.035, float(profile.detection_threshold(np.array(d))))
        # Neighboring echoes can move across bins because of the wide cone.
        values = [ref[i] for i in (slot-1,slot,slot+1) if i in ref]
        return bool(values and all(d < v - threshold for v in values))


@dataclass(frozen=True, slots=True)
class Detection:
    center: np.ndarray
    strong: bool
    immediate: bool
    width_m: float = 0.0
    grouped: bool = False
    points: np.ndarray | None = None
    echo_confirmed: bool = False
    echo_conflict: bool = False
    repeated: bool = False


def _span(points: np.ndarray, origin: np.ndarray, widths=None) -> float:
    """Visible cross-range envelope; the sensor cannot see the rear surface."""
    xy = points[:, :2] - origin[:2]
    x, y = np.median(xy, axis=0)
    distance = max(1e-6, float(np.hypot(x, y)))
    along = xy @ np.array((y, -x)) / distance
    cell = distance * HALF_SLOPE / 4
    radii = 0.5 * (cell if widths is None else np.maximum(widths, cell))
    return float(np.max(along + radii) - np.min(along - radii))


def _merge_limit(distance: float) -> float:
    # Based on the actual range, not the GUI's maximum range.
    return min(0.24, 0.020 + 1.65 * (HALF_SLOPE / 4) * distance)


def supported(scan: Scan, mask: np.ndarray) -> np.ndarray:
    """Require another adjacent return at similar depth, without wrapping edges."""
    depth = np.where(mask, scan.depth, np.nan)
    padded = np.pad(depth, 1, constant_values=np.nan)
    neighbors = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    tolerance = 0.014 + 0.08 * depth
    return mask & ((np.abs(neighbors - depth[..., None, None]) <= tolerance[..., None, None]).sum(axis=(-1,-2)) >= 2)


def group_zones(near: np.ndarray, strong: np.ndarray, scan: Scan,
                profile: RangeProfile, repeated=None) -> list[Detection]:
    unvisited = set(zip(*np.nonzero(near)))
    detections = []
    while unvisited:
        first = min(unvisited)
        unvisited.remove(first)
        group = [first]
        stack = [first]
        while stack:
            r, c = stack.pop()
            for row in range(r - 1, r + 2):
                for col in range(c - 1, c + 2):
                    other = (row, col)
                    if other not in unvisited:
                        continue
                    gap = abs(scan.depth[r, c] - scan.depth[other])
                    if gap <= profile.cluster + 0.035 * min(scan.depth[r, c], scan.depth[other]):
                        unvisited.remove(other)
                        group.append(other)
                        stack.append(other)
            # Bridge one missing column on a continuous face. A valid
            # farther return in the gap is evidence of two separate items.
            for dc in (-2, 2):
                other = (r, c + dc)
                mid = c + dc // 2
                if other not in unvisited or scan.valid[r, mid]:
                    continue
                tol = .012 + .045 * min(scan.depth[r,c], scan.depth[other])
                if abs(scan.depth[r,c] - scan.depth[other]) > tol:
                    continue
                # Both fragments must have matching support in another row.
                for rr in (r - 1, r + 1):
                    if (0 <= rr < near.shape[0] and not scan.valid[rr, mid]
                            and near[rr,c] and near[rr,c+dc]
                            and abs(scan.depth[rr,c] - scan.depth[r,c]) <= tol
                            and abs(scan.depth[rr,c+dc] - scan.depth[r,c]) <= tol):
                        unvisited.remove(other)
                        group.append(other)
                        stack.append(other)
                        break
        rows, cols = zip(*group)
        count = np.count_nonzero(strong[rows, cols])
        points = scan.points[rows, cols]
        center = np.median(points, axis=0)
        detections.append(Detection(center, count > 0, count >= 2, _span(points, scan.origin), points=points.copy(),
                                    repeated=repeated is not None and bool(repeated[rows, cols].any())))
    return detections


def merge_radar_detections(detections: list[Detection], origin: np.ndarray,
                           profile: RangeProfile) -> list[Detection]:
    """Merge height fragments, without chaining a line of points into one object."""
    if not detections or all(d.grouped for d in detections):
        return detections
    groups: list[list[Detection]] = []
    for detection in sorted(detections, key=lambda d: tuple(d.center)):
        xy = detection.center[:2]
        distance = float(np.linalg.norm(xy - origin[:2]))
        candidates = []
        for i, group in enumerate(groups):
            worst = 0.0
            for other in group:
                gap = float(np.linalg.norm(xy - other.center[:2]))
                reach = min(distance, float(np.linalg.norm(other.center[:2] - origin[:2])))
                # Broad regions require overlap or a very small gap.
                scale = _merge_limit(reach)
                width = (other.width_m + detection.width_m) * 0.5
                limit = max(scale, width + 0.012)
                worst = max(worst, gap / limit)
                if worst > 1:
                    break
            if worst <= 1:
                candidates.append((worst, i))
        if candidates:
            groups[min(candidates)[1]].append(detection)
        else:
            groups.append([detection])
    result = []
    for group in groups:
        points = np.array([d.center for d in group])
        width = _span(points, origin, [d.width_m for d in group])
        result.append(Detection(np.median(points, axis=0), any(d.strong for d in group),
                                any(d.immediate for d in group), width, True,
                                np.vstack([d.points if d.points is not None else d.center[None,:] for d in group]),
                                repeated=any(d.repeated for d in group)))
    return result


@dataclass(slots=True)
class _Track:
    center: np.ndarray
    seen: float
    observations: deque[tuple[int, bool]] = field(default_factory=lambda: deque(maxlen=3))
    position_samples: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=7))
    path: deque[tuple[float, np.ndarray]] = field(default_factory=lambda: deque(maxlen=60))
    confirmed: bool = False
    cleared: bool = False
    clear_votes: int = 0
    track_id: int = 0
    surface: Surface = field(default_factory=Surface)
    widths: deque[float] = field(default_factory=lambda: deque(maxlen=7))
    echo_seen: float = -float('inf')


@dataclass(frozen=True, slots=True)
class Marker:
    center: np.ndarray
    seen: float
    visible: bool
    path: tuple[tuple[float, np.ndarray], ...]
    width_m: float = 0.0
    track_id: int = 0
    contour: np.ndarray | None = None
    locked: bool = False
    echo_confirmed: bool = False


class Tracker:
    def __init__(self) -> None:
        self._tracks: list[_Track] = []
        self._index = 0
        self._next_id = 1
        self._sweep = None

    def update(self, detections: list[Detection], scan: Scan, profile: RangeProfile, now: float,
               *, near_radar: bool = False, sweep: int | None = None, require_repeat: bool = False) -> None:
        self._repeat_required = require_repeat
        if sweep is not None and sweep != self._sweep:
            for track in self._tracks:
                track.surface.finish()
                if track.surface.misses >= 2 and track.surface.fixed is not None:
                    track.cleared = True
            self._sweep = sweep
        detections = merge_radar_detections(detections, scan.origin, profile)
        self._index += 1
        self.prune(now, near_radar=near_radar)
        pairs = []
        for i, track in enumerate(self._tracks):
            if track.cleared:
                continue
            elapsed = now - track.seen
            for j, detection in enumerate(detections):
                offset = track.center - detection.center
                distance = float(np.linalg.norm(offset[:2]))
                reach = np.linalg.norm(detection.center - scan.origin)
                if near_radar or reach <= 0.65:
                    limit = _merge_limit(reach) + min(0.012, 0.08 * elapsed)
                else:
                    limit = profile.cluster + 0.08 * reach + min(0.11, 0.45 * elapsed)
                if track.widths:
                    limit = max(limit, min(0.30, max(track.widths) * 0.55 + 0.012))
                shape = track.surface.fixed or track.surface.preview
                if shape is not None and detection.points is not None:
                    # Opposite passes first see opposite edges of a wide book.
                    delta = shape[2][:,None,:2] - detection.points[None,:,:2]
                    gap = float(np.min(np.linalg.norm(delta, axis=2)))
                    if gap <= max(.022, .095*reach):
                        distance = min(distance, gap)
                if distance <= limit:
                    pairs.append((distance, i, j))
        updated: set[int] = set()
        used: set[int] = set()
        for _, i, j in sorted(pairs):
            if i not in updated and j not in used:
                self._observe(self._tracks[i], detections[j], now, near_radar or require_repeat)
                updated.add(i)
                used.add(j)

        returns = scan.radial[scan.valid]
        rays = (scan.points[scan.valid] - scan.origin) / returns[:, None]
        for i, track in enumerate(self._tracks):
            if i not in updated and track.confirmed and not track.cleared:
                heading = track.center - scan.origin
                distance = float(np.linalg.norm(heading))
                if distance > 0 and np.any((rays @ (heading / distance) >= cos(radians(4.5)))
                                           & (returns >= distance + profile.threshold)):
                    track.clear_votes += 1
                    # A fixed contour is historical evidence, not a permanent object.
                    # Three independent observations of free range retire it.
                    track.cleared = track.clear_votes >= (3 if track.surface.fixed is not None else 2)

        for j, detection in enumerate(detections):
            if j not in used:
                track = _Track(detection.center, now, track_id=self._next_id)
                self._next_id += 1
                self._observe(track, detection, now, near_radar or require_repeat)
                self._tracks.append(track)

    def _observe(self, track: _Track, detection: Detection, now: float, near_radar: bool) -> None:
        if near_radar:
            track.position_samples.append(detection.center.copy())
            track.center = np.median(np.asarray(track.position_samples), axis=0)
        else:
            track.center = 0.55 * detection.center + 0.45 * track.center
        if self._sweep is not None and detection.points is not None:
            track.surface.add(detection.points)
        if detection.width_m > 0:
            track.widths.append(detection.width_m)
        track.seen = now
        track.clear_votes = 0
        track.observations.append((self._index, detection.strong))
        votes = [strong for frame, strong in track.observations if self._index - frame < 3]
        if detection.echo_confirmed:
            track.echo_seen = now
            # A single weak return cannot promote a noise spike to a track.
            track.confirmed |= detection.immediate and not self._repeat_required
        # A farther echo through a central cluster warrants one more
        # observation, not rejection: soft or angled items can miss sonar.
        required = 3 if detection.echo_conflict and now - track.echo_seen > .6 else 2
        track.confirmed |= detection.repeated and not detection.echo_conflict
        track.confirmed |= (detection.immediate and not near_radar and not detection.echo_conflict) or sum(votes) >= required
        if track.confirmed:
            if near_radar and track.path:
                stamp, point = track.path[-1]
                if now - stamp <= 0.65 and np.linalg.norm(track.center[:2] - point[:2]) < 0.008:
                    return
            track.path.append((now, track.center))

    def prune(self, now: float, *, near_radar: bool = False) -> None:
        confirmed_age = 24 if self._sweep is not None else (12 if near_radar else 5)
        self._tracks = [track for track in self._tracks
                        if now - track.seen <= (confirmed_age if track.confirmed and not track.cleared
                                                else 3 if track.confirmed else 0.60)]
        for track in self._tracks:
            while track.path and now - track.path[0][0] > 3.0:
                track.path.popleft()

    def markers(self, now: float, *, near_radar: bool = False) -> tuple[Marker, ...]:
        self.prune(now, near_radar=near_radar)
        result = []
        for t in self._tracks:
            if not t.confirmed:
                continue
            shape = t.surface.fixed or t.surface.preview
            if shape is None:
                center, width, line = t.center, float(np.median(t.widths)) if t.widths else 0., None
            else:
                center, width, line = shape
            visible = not t.cleared and (shape is not None or not near_radar or now-t.seen <= 1.2)
            result.append(Marker(center, t.seen, visible, tuple(t.path), width, t.track_id,
                                 line, t.surface.fixed is not None, now - t.echo_seen < 5.0))
        return tuple(result)

    def silence(self) -> None:
        self._tracks.clear()
        self._sweep = None


def in_radar_sector(points: np.ndarray, profile: RangeProfile, sector: int = RADAR_HALF_SECTOR_DEG) -> np.ndarray:
    radius = np.linalg.norm(points[..., :2], axis=-1)
    bearing = np.degrees(np.arctan2(points[..., 0], points[..., 1]))
    return (radius <= profile.limit) & (np.abs(bearing) <= sector)

