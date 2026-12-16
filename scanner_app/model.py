from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import cos, radians, tan
from pathlib import Path

import numpy as np

from .detection import (
    Background, Marker, RoomCalibration, Tracker, group_zones, in_radar_sector, supported,
    merge_radar_detections, Detection, SpatialCalibration,
)
from .geometry import Geometry, RangeProfile, Scan, SONAR_HALF_ANGLE_DEG, SonarReading
from .foreground import ForegroundCloud
from .mapping import VoxelGrid, fit_plane, save_ply, smooth_planes
from .protocol import SensorSource, Flags, Frame, Mode, SonarState

EMPTY = np.empty((0, 3))


@dataclass(slots=True)
class _Observation:
    point: np.ndarray
    time: float
    count: int = 1


class Fusion:
    def __init__(self) -> None:
        self.echoes: dict[tuple[int, int], _Observation] = {}
        self.labels: dict[tuple[int, int], _Observation] = {}
        self.last_echo_us = 0
        self.echo_count = 0
        self.timeout_count = 0
        self.last_success_at = -float("inf")
        self.echo_fault = ""
        self.echo_at = -float("inf")
        self.echo_text = ""
        self.last_fused_us = 0

    def update(self, frame: Frame, scan: Scan, profile: RangeProfile, now: float,
               *, lidar_foreground: np.ndarray | None = None) -> None:
        sonar = scan.sonar
        if sonar is None:
            return
        key = (round(frame.sonar_pitch / 2), round(sonar.yaw / 3.0))
        if sonar.time_us > self.last_echo_us:
            self.last_echo_us = sonar.time_us
            self.echo_at = now
            if sonar.state == SonarState.ECHO:
                self.echo_count += 1
                self.last_success_at = now
                self.echo_fault = ""
            else:
                self.timeout_count += 1
                if frame.flags & Flags.ECHO_DIAGNOSTICS:
                    if frame.flags & Flags.ECHO_HIGH:
                        self.echo_fault = "ECHO высок до импульса"
                    elif not frame.flags & Flags.ECHO_RISE:
                        self.echo_fault = "нет фронта ECHO"
                    elif not frame.flags & Flags.ECHO_FALL:
                        self.echo_fault = "нет спада ECHO"
                    else:
                        self.echo_fault = "импульс вне диапазона"
            self.echo_text = ("Сонар · нет эха" if sonar.state == SonarState.TIMEOUT else
                              f"Сонар · эхо {sonar.distance*100:.1f} см" +
                              (" · вне дальности" if sonar.distance > profile.limit else ""))
            if sonar.state == SonarState.TIMEOUT and self.echo_fault:
                self.echo_text += " · " + self.echo_fault
            if sonar.state == SonarState.ECHO:
                self.echoes[key] = _Observation(sonar.point, now)
            else:
                self.echoes.pop(key, None)
        if lidar_foreground is None:
            return
        if (sonar.time_us <= self.last_fused_us or not frame.pose_valid
                or not (frame.flags & Flags.SONAR_SAME_SWEEP)
                or abs(sonar.time_us - frame.time_us) > 48000
                or abs(frame.yaw - frame.sonar_yaw) > 1.85
                or abs(frame.pitch - frame.sonar_pitch) > 0.5):
            return
        self.last_fused_us = sonar.time_us
        # Sonar agreement is supplementary evidence, never a reason to hide
        # a measured lidar foreground or create a synthetic second object.
        if sonar.state == SonarState.ECHO:
            self.labels.pop(key, None)
        else:
            center_valid = scan.valid[2:6, 2:6]
            center_points = scan.points[2:6, 2:6][center_valid]
            relative = center_points - sonar.origin
            distances = np.linalg.norm(relative, axis=1)
            if (not len(distances) or now - self.last_success_at > 8.0
                    or frame.flags & Flags.ECHO_HIGH):
                return
            aimed = (relative @ sonar.direction >= distances * cos(radians(SONAR_HALF_ANGLE_DEG)))
            aimed &= distances <= min(profile.limit, 4.5)
            center_foreground = supported(scan, lidar_foreground)[2:6, 2:6][center_valid]
            aimed &= center_foreground
            if np.any(aimed):
                i = np.argmin(np.where(aimed, distances, np.inf))
                self._confirm(key, center_points[i], distances[i], profile, now)

    def associate(self, detections: list[Detection], scan: Scan) -> list[Detection]:
        # A sonar reading is a cone, not a second point-sized object.
        sonar = scan.sonar
        if sonar is None or sonar.state != SonarState.ECHO:
            return detections
        candidates = []
        gate = max(.035, min(.12, .025 + .04 * sonar.distance))
        for index, detection in enumerate(detections):
            points = detection.points
            if points is None or not detection.strong or (len(points) < 2 and not detection.repeated):
                continue
            relative = points - sonar.origin
            ranges = np.linalg.norm(relative, axis=1)
            aimed = relative @ sonar.direction >= ranges * cos(radians(SONAR_HALF_ANGLE_DEG))
            error = np.abs(ranges - sonar.distance)
            # A nearer echo can belong to another object in the cone.
            # Only a consistently farther one contradicts the lidar patch.
            if (np.count_nonzero(aimed) >= 2
                    and np.all(ranges[aimed] + gate < sonar.distance)):
                detections[index] = replace(detection, echo_conflict=True)
            matched = error[aimed & (error <= gate)]
            if len(matched) >= (1 if detection.repeated and len(points) == 1 else 2):
                candidates.append((float(np.median(matched)), index))
        candidates.sort()
        if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] > .025):
            index = candidates[0][1]
            detections[index] = replace(detections[index], echo_confirmed=True, strong=True)
            self.echo_text += " · совпало с лидаром"
        return detections

    def _confirm(self, key: tuple[int, int], point: np.ndarray, distance: float,
                 profile: RangeProfile, now: float) -> None:
        old_key = min(
            (k for k in self.labels if k[0] == key[0] and abs(k[1] - key[1]) <= 1),
            key=lambda k: np.linalg.norm(self.labels[k].point - point),
            default=None,
        )
        limit = 2 * profile.cluster + 0.08 * distance
        if old_key is not None:
            old = self.labels[old_key]
            if now - old.time <= 12 and np.linalg.norm(old.point - point) < limit:
                self.labels.pop(old_key)
                self.labels[key] = _Observation(0.50 * old.point + 0.50 * point, now, 2)
                return
        self.labels[key] = _Observation(point, now, 1)

    def points(self, now: float, max_age: float) -> tuple[np.ndarray, np.ndarray]:
        self.echoes = {key: value for key, value in self.echoes.items() if now - value.time <= max_age}
        self.labels = {key: value for key, value in self.labels.items() if now - value.time <= max_age}
        absorber = [value.point for value in self.labels.values() if value.count >= 2 and now - self.last_success_at <= 8.0]
        return (_xyz([value.point for value in self.echoes.values()]), _xyz(absorber))


def _xyz(points: list[np.ndarray]) -> np.ndarray:
    return np.array(points).reshape(-1, 3) if points else EMPTY


def _sonar_cone(sonar: SonarReading | None, limit: float) -> np.ndarray:
    if sonar is None:
        return EMPTY
    right = np.cross(sonar.direction, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, sonar.direction)
    angles = np.linspace(0, 2 * np.pi, 17)[:-1]
    edge = sonar.origin + limit * sonar.direction + limit * tan(radians(SONAR_HALF_ANGLE_DEG)) * (
        np.cos(angles[:, None]) * right + np.sin(angles[:, None]) * up)
    return np.vstack((sonar.origin, edge))


@dataclass(frozen=True, slots=True)
class Scene:
    mode: Mode
    range: RangeProfile
    yaw: float | None
    direction: int
    calibration_passes: int | None
    lidar_status: str
    outline: np.ndarray
    lidar: np.ndarray
    confirmed_voxels: int
    sonar: np.ndarray
    absorber: np.ndarray
    cone: np.ndarray
    sonar_cone: np.ndarray
    markers: tuple[Marker, ...]
    ping_distance: float | None
    pitch: float | None = None
    sector: int = 40
    echo_status: str = "Сонар · ожидание измерений"
    calibration_total: int = 2
    background_ready: bool = False
    sonar_reference: np.ndarray = field(default_factory=lambda: EMPTY)
    foreground: np.ndarray = field(default_factory=lambda: EMPTY)


class ScannerModel:
    def __init__(self) -> None:
        self.geometry = Geometry()
        self.mode = Mode.RADAR
        self.direct = False
        self.hybrid = True
        self.source = SensorSource.HYBRID
        self.sector = 40
        self.profiles = {Mode.RADAR: RangeProfile.for_cm(400), Mode.SCAN3D: RangeProfile.for_cm(400)}
        self.new_session()

    @property
    def profile(self) -> RangeProfile:
        return self.profiles[self.mode]

    @property
    def near_radar(self) -> bool:
        return self.mode == Mode.RADAR and self.profile.step_radar

    def new_session(self) -> None:
        self.background = Background(self.sector)
        self.calibration: RoomCalibration | None = RoomCalibration(sector=self.sector)
        self.scan_background: dict[int, Background] = {}
        self.spatial_calibration = None
        self.spatial_ready = False
        self.sonar_calibration = None
        self.sonar_background = {}
        self.voxels = VoxelGrid(self.profiles[Mode.SCAN3D])
        self.foreground = ForegroundCloud()
        self._last_foreground = None
        self.tracker = Tracker()
        self.fusion = Fusion()
        self._outline = EMPTY
        self._surfaces = EMPTY
        self._outline_revision = -1
        self._outline_at = 0.0
        self._surface_at = 0.0
        self._surfaces_dirty = True
        self._confirmed_count = 0
        self._last_sweep: int | None = None
        self._yaw: float | None = None
        self._pitch: float | None = None
        self._direction = 1
        self._sampled_at = 0.0
        self._last_scan: Scan | None = None
        self._last_good: Scan | None = None
        self._good_at = 0.0
        self._step_radar = False
        self._table_plane: tuple[np.ndarray, np.ndarray] | None = None

    def set_source(self, source: SensorSource) -> None:
        self.source = source
        self.spatial_calibration = None
        self.sonar_calibration = None
        self.hybrid = source == SensorSource.HYBRID
        self.lose_live_data()

    def select_mode(self, mode: Mode) -> None:
        if mode == self.mode:
            return
        self.mode = mode
        self.spatial_calibration = None
        self.sonar_calibration = None
        self.lose_live_data()

    def lose_live_data(self) -> None:
        self.foreground.clear()
        self._last_foreground = None
        self._yaw = None
        self._pitch = None
        self._last_sweep = None
        self._last_scan = None
        self._last_good = None
        self._step_radar = False
        self.tracker.silence()
        self.fusion = Fusion()
        if self.calibration is not None:
            self.calibration = RoomCalibration(sector=self.sector)
        if self.spatial_calibration is not None:
            self.spatial_calibration = SpatialCalibration(self.sector, None, spatial=True, sonar=False)
        if self.sonar_calibration is not None:
            self.sonar_calibration = SpatialCalibration(self.sector, None, spatial=self.mode == Mode.SCAN3D, sonar=True)

    def set_range(self, cm: int) -> None:
        if cm == self.profile.cm:
            return
        self.foreground.clear()
        self._last_foreground = None
        self.profiles[self.mode] = RangeProfile.for_cm(cm)
        self.fusion = Fusion()
        self.tracker.silence()
        if self.mode == Mode.SCAN3D:
            self.voxels.regrid(self.profile, self.geometry.pivot)
            self._surfaces_dirty = True
            self._surface_at = 0
        else:
            self._outline_revision = -1
            self._outline_at = 0

    def set_sector(self, degrees: int) -> None:
        if degrees != self.sector:
            self.sector = degrees
            self.reset_radar_background()
            self.clear_3d()

    def reset_radar_background(self) -> None:
        self.lose_live_data()
        self.background = Background(self.sector)
        self.calibration = RoomCalibration(sector=self.sector)
        self._outline = EMPTY
        self._outline_revision = -1
        self._table_plane = None
        self.sonar_background.pop(Mode.RADAR, None)
        self.sonar_calibration = None

    def remember_room(self) -> None:
        self.foreground.clear()
        self._last_foreground = None
        self.tracker.silence()
        self.fusion = Fusion()
        if self.source == SensorSource.SONAR:
            self.sonar_background.pop(self.mode, None)
            self.sonar_calibration = SpatialCalibration(self.sector, self._last_sweep,
                spatial=self.mode == Mode.SCAN3D, sonar=True)
        elif self.mode == Mode.SCAN3D:
            self.clear_3d()
            self.spatial_calibration = SpatialCalibration(self.sector, self._last_sweep,
                spatial=True, sonar=False)
        else:
            self.calibration = RoomCalibration(self._last_sweep, sector=self.sector)

    def clear_3d(self) -> None:
        self.foreground.clear()
        self._last_foreground = None
        self.voxels = VoxelGrid(self.profiles[Mode.SCAN3D])
        self.scan_background.clear()
        self.spatial_calibration = None
        self.spatial_ready = False
        self.sonar_background.pop(Mode.SCAN3D, None)
        if self.mode == Mode.SCAN3D:
            self.sonar_calibration = None
        self._surfaces = EMPTY
        self._surfaces_dirty = True
        self._surface_at = 0
        self._confirmed_count = 0
        if self.mode == Mode.SCAN3D:
            self.tracker.silence()
            self.fusion = Fusion()
            self._last_good = None

    def set_level(self, pitch: float, roll: float) -> None:
        self.foreground.clear()
        self._last_foreground = None
        rotation = self.geometry.set_level(pitch, roll)
        self.voxels.regrid(self.voxels.profile, self.geometry.pivot, rotation)
        self._surfaces_dirty = True
        self._surface_at = 0
        self._outline_revision = -1
        self._outline_at = 0
        self._last_scan = None
        self._last_good = None
        self.tracker.silence()
        self.fusion = Fusion()
        self._update_radar_table()

    def _update_radar_table(self) -> None:
        points = self.background.reference_points(self.geometry)
        close = (np.linalg.norm(points[:, :2], axis=1) <= 0.65) & (np.abs(points[:, 2]) <= 0.025)
        self._table_plane = fit_plane(points[close], 0.006, table=True, minimum=18)

    def align_table(self) -> tuple[float, float]:
        points = np.vstack((self.voxels.points(confirmed=True),
                            self.background.reference_points(self.geometry)))
        radial = np.linalg.norm(points[:, :2], axis=1)
        near_table = (radial < 1.4) & (np.abs(points[:, 2]) < 0.035 + 0.09 * radial)
        fit = fit_plane(points[near_table], 0.013, table=True)
        if fit is None:
            raise ValueError("Стол ещё не виден на нескольких проходах. Можно задать наклон и крен вручную.")
        angles = self.geometry.level_angles(fit[0])
        if max(map(abs, angles)) > 15:
            raise ValueError("Плоскость вне допустимой поправки ±15°. Проверьте положение основания.")
        return tuple(round(angle, 2) for angle in angles)

    def ingest(self, frame: Frame, now: float) -> None:
        self._yaw, self._direction = frame.yaw, frame.direction
        self._pitch = frame.pitch
        self._last_sweep, self._sampled_at = frame.sweep, now
        self._step_radar = bool(frame.flags & Flags.STEP_RADAR)
        scan = self.geometry.project(frame, self.profile.limit)
        self._last_scan = scan
        if self.source == SensorSource.SONAR:
            fresh = scan.sonar is not None and scan.sonar.time_us > self.fusion.last_echo_us
            self.fusion.update(frame, scan, self.profile, now)
            if self.sonar_calibration is not None:
                if self.sonar_calibration.update(frame, scan):
                    self.sonar_background[self.mode] = self.sonar_calibration
                    self.sonar_calibration = None
                self.fusion.echoes.clear()
            elif fresh and self.mode in self.sonar_background:
                if not self.sonar_background[self.mode].foreground_echo(frame, scan, self.profile):
                    self.fusion.echoes.pop((round(frame.sonar_pitch / 2), round(scan.sonar.yaw / 3.0)), None)
            return
        if self.mode == Mode.RADAR and not self.direct and self.calibration is not None:
            learned = self.calibration.update(frame, scan if frame.pose_valid else None)
            if learned is not None:
                self.background = learned
                self.calibration = None
                self._outline_revision = -1
                self.fusion.labels.clear()
                self._update_radar_table()
        if not frame.pose_valid:
            self.fusion.update(frame, scan, self.profile, now)
            return
        self._last_good, self._good_at = scan, now
        self._last_foreground = None
        if self.mode == Mode.RADAR and self.direct:
            # Tabletop mode: no learned background required. Z is relative to the base.
            mask = scan.valid & self._in_range(scan.points) & (scan.points[..., 2] > 0.012)
            foreground = strong = supported(scan, mask)
        elif self.mode == Mode.RADAR:
            if self.calibration is not None:
                self.fusion.update(frame, scan, self.profile, now)
                return
            foreground, strong = self.background.compare(
                frame, scan, self.profile, table_plane=self._table_plane if self.near_radar else None)
        else:
            if self.spatial_calibration is not None:
                complete = self.spatial_calibration.update(frame, scan)
                self.voxels.integrate(scan, np.zeros_like(scan.valid), self.geometry.pivot)
                self._surfaces_dirty = True
                self.fusion.update(frame, scan, self.profile, now)
                if complete:
                    self.scan_background = self.spatial_calibration.references
                    self.spatial_calibration = None
                    self.spatial_ready = True
                    self.fusion = Fusion()
                return
            pitch = round(frame.pitch * 100)
            background = self.scan_background.get(pitch)
            if background is None:
                background = self.scan_background[pitch] = Background(self.sector)
            foreground, strong = background.compare(frame, scan, self.profile, spatial=self.spatial_ready)
            # Once the room is recorded, keep the reference immutable.
            if not self.spatial_ready:
                self.voxels.integrate(scan, foreground, self.geometry.pivot)
                self._surfaces_dirty = True
        last_fused = self.fusion.last_fused_us
        self.fusion.update(frame, scan, self.profile, now,
                           lidar_foreground=foreground if self.hybrid else None)
        inside = self._in_range(scan.points)
        self._last_foreground = foreground
        mask = foreground & inside
        dense = supported(scan, mask)
        fresh_echo = self.hybrid and self.fusion.last_fused_us > last_fused
        repeated = self.foreground.sparse_support(frame, scan, mask, dense, now, fresh_echo)
        reliable = dense | repeated
        self.foreground.update(frame, scan, mask, strong | repeated, now, self.mode == Mode.SCAN3D,
                               background.near_wall(frame, scan) if self.mode == Mode.SCAN3D and self.spatial_ready else None,
                               repeated=repeated)
        detections = group_zones(reliable, (strong | repeated) & reliable, scan, self.profile, repeated)
        if fresh_echo:
            detections = self.fusion.associate(merge_radar_detections(detections, scan.origin, self.profile), scan)
        self.tracker.update(detections, scan, self.profile, now, near_radar=self.near_radar,
                            require_repeat=self.mode == Mode.RADAR and not self.direct,
                            sweep=frame.sweep if self.mode == Mode.RADAR else None)

    def _in_range(self, points: np.ndarray) -> np.ndarray:
        if self.mode == Mode.RADAR:
            return in_radar_sector(points, self.profile, self.sector)
        return np.linalg.norm(points - self.geometry.pivot, axis=-1) <= self.profile.limit

    def _filter_points(self, points: np.ndarray) -> np.ndarray:
        return points[self._in_range(points)] if len(points) else EMPTY

    def snapshot(self, now: float) -> Scene:
        profile = self.profile
        calibration = None
        if self.mode == Mode.RADAR:
            if not self.direct and self.calibration is not None:
                calibration = len(self.calibration.complete)
            if (self.background.revision != self._outline_revision
                    and now - self._outline_at > 0.22):
                self._outline = self.background.contour(self.geometry, profile)
                self._outline_revision = self.background.revision
                self._outline_at = now
            scan = self._last_good
            mask = (scan.valid if self._last_foreground is None else scan.valid & ~self._last_foreground) if scan is not None else None
            lidar = (self._filter_points(scan.points[mask])
                     if scan is not None and now - self._good_at < 0.45 else EMPTY)
            outline = EMPTY if self.direct else self._outline
        else:
            outline = EMPTY
            if self._surfaces_dirty and now - self._surface_at > 0.32:
                points, trusted = self.voxels.points(), self.voxels.points(confirmed=True)
                self._surfaces = self._filter_points(smooth_planes(trusted if self.spatial_ready else points, profile.voxel, trusted))
                self._confirmed_count = len(trusted)
                self._surface_at = now
                self._surfaces_dirty = False
            lidar = self._surfaces
        sonar, absorber = self.fusion.points(now, 5.0 if self.mode == Mode.RADAR else 18.0)
        scan = self._last_scan
        live = scan is not None and now - self._sampled_at < 0.6
        lidar_status = "Лидар · ожидание кадров"
        cone = EMPTY
        sonar_cone = EMPTY
        if live:
            zones = np.count_nonzero(scan.valid)
            lidar_status = f"Лидар · {zones} зон со статусом 5"
            if zones:
                distances = np.linalg.norm(scan.points[scan.valid, :2], axis=-1)
                lidar_status += f" · ближайший отклик {distances.min()*100:.0f} см"
            if self._last_good is None or now - self._good_at >= 0.6:
                lidar_status += " · ожидание угла"
            elif zones and not np.any(scan.valid & self._in_range(scan.points)):
                lidar_status += " · вне диапазона"
            if self._step_radar:
                lidar_status += " · съёмка с остановкой"
            origin = scan.cone[0]
            vectors = scan.cone[1:] - origin
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            cone = np.vstack((origin, origin + profile.limit * vectors))
            sonar_cone = _sonar_cone(scan.sonar, profile.limit)
        sonar_reference = EMPTY
        total = 2
        ready = self.calibration is None if self.mode == Mode.RADAR else self.spatial_ready
        if self.mode == Mode.SCAN3D and self.spatial_calibration is not None:
            calibration = len(self.spatial_calibration.complete)
            total = self.spatial_calibration.total
        if self.source == SensorSource.SONAR:
            calibration = None if self.sonar_calibration is None else len(self.sonar_calibration.complete)
            total = 6 if self.mode == Mode.SCAN3D else 2
            ready = self.mode in self.sonar_background
            captured = self.sonar_calibration or self.sonar_background.get(self.mode)
            if captured is not None:
                sonar_reference = self._filter_points(captured.points())
            outline, lidar, cone = EMPTY, EMPTY, EMPTY
            lidar_status = "Лидар выключен · режим сонар" if live else "Лидар · режим сонар (ожидание)"
        foreground = self._filter_points(self.foreground.points(now, self.mode == Mode.SCAN3D, profile.voxel))
        markers = tuple(marker for marker in self.tracker.markers(now, near_radar=self.near_radar)
                        if self._in_range(marker.center))
        nearest = min((float(np.linalg.norm(marker.center[:2])) for marker in markers
                       if marker.visible and now - marker.seen < (0.50 if self.near_radar else 0.32)), default=None)
        return Scene(self.mode, profile, self._yaw if live else None, self._direction,
                     calibration, lidar_status, outline, lidar, (0 if self.source == SensorSource.SONAR else self._confirmed_count), self._filter_points(sonar),
                     self._filter_points(absorber),
                     cone, sonar_cone, markers, nearest, self._pitch if live else None, self.sector,
                     (self.fusion.echo_text if now - self.fusion.echo_at < 1.0 else "Сонар · ожидание измерений")
                     + (f" · эхо: {self.fusion.echo_count}/{self.fusion.echo_count + self.fusion.timeout_count}"
                        if self.fusion.echo_count + self.fusion.timeout_count else ""), total, ready, sonar_reference, foreground)

    def export(self, path: Path) -> int:
        points = smooth_planes(self.voxels.points(confirmed=True), self.voxels.profile.voxel)
        points = points[np.linalg.norm(points - self.geometry.pivot, axis=1) <= self.voxels.profile.limit]
        save_ply(path, points)
        return len(points)

