from __future__ import annotations

import math
import time
from enum import Enum
from math import cos, radians, sin

import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QVector3D
from PyQt6.QtWidgets import QWidget

from .geometry import RADAR_HALF_SECTOR_DEG, RangeProfile
from .model import EMPTY, Scene


class Source(Enum):
    HYBRID = "Гибрид"
    LIDAR = "Лидар"
    SONAR = "Сонар"


LIDAR_COLOR = "#56d9b8"
SONAR_COLOR = "#e8c477"
ABSORBER_COLOR = "#ff974e"
TARGET_COLOR = "#ff5e67"


def distance_label(distance: float, profile: RangeProfile) -> str:
    if profile.limit < 1.5:
        return f"{round(distance * 100)} см"
    return f"{distance:.2f}".replace(".", ",") + " м"


class RadarView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.source = Source.HYBRID
        self.profile = RangeProfile.for_cm(400)
        self.scene: Scene | None = None
        self._sweep_from: float | None = None
        self._sweep_to: float | None = None
        self._sweep_at = 0.0
        self._animator = QTimer(self)
        self._animator.setInterval(33)
        self._animator.timeout.connect(self._animate)
        self._animator.start()
        self.setMinimumHeight(310)

    def _animate(self) -> None:
        if self.isVisible() and self._sweep_to is not None:
            self.update()

    def set_scene(self, scene: Scene) -> None:
        if self._sweep_to != scene.yaw:
            now = time.monotonic()
            self._sweep_from = self._angle(now)
            self._sweep_to = scene.yaw
            self._sweep_at = now
        self.scene = scene
        self.profile = scene.range
        self.update()

    def set_source(self, source: Source) -> None:
        self.source = source
        self.update()

    def _angle(self, now: float) -> float | None:
        if self._sweep_from is None or self._sweep_to is None:
            return self._sweep_to
        fraction = min(1.0, (now - self._sweep_at) / 0.065)
        return self._sweep_from + fraction * (self._sweep_to - self._sweep_from)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#071715"))
        font = self.font()
        font.setPixelSize(13)
        painter.setFont(font)
        labels = []
        bounds = QRectF(self.rect()).adjusted(7, 7, -7, -7)
        now = time.monotonic()
        sector = self.scene.sector if self.scene is not None else RADAR_HALF_SECTOR_DEG
        origin = QPointF(self.width() / 2, self.height() - 32)
        scale = max(1.0, min((origin.y() - 39) / self.profile.limit,
                    (origin.x() - 95) / (self.profile.limit * sin(radians(sector)))))

        def xy(x: float, y: float) -> QPointF:
            return QPointF(origin.x() + x * scale, origin.y() - y * scale)

        def polar(radius: float, angle: float) -> QPointF:
            return xy(radius * sin(radians(angle)), radius * cos(radians(angle)))

        wedge = QPainterPath(origin)
        for angle in range(-sector, sector + 1):
            wedge.lineTo(polar(self.profile.limit, angle))
        wedge.closeSubpath()
        painter.fillPath(wedge, QColor("#0b211f"))
        beam = self._angle(now)
        scene = self.scene
        if self.source == Source.SONAR:
            sonar_cone = scene.sonar_cone if scene is not None else EMPTY
            if len(sonar_cone):
                axis = np.mean(sonar_cone[1:] - sonar_cone[0], axis=0)
                beam = math.degrees(math.atan2(axis[0], axis[1]))
            else:
                beam = None
        if beam is not None and scene is not None:
            for i in range(12, 0, -1):
                angle = beam - scene.direction * i * 0.9
                next_angle = angle + scene.direction * 0.94
                if abs(angle) >= sector or abs(next_angle) >= sector:
                    continue
                path = QPainterPath(origin)
                path.lineTo(polar(self.profile.limit, angle))
                path.lineTo(polar(self.profile.limit, next_angle))
                path.closeSubpath()
                painter.fillPath(path, QColor(58, 225, 172, 48 - i * 3))

        for radius in self.profile.rings:
            path = QPainterPath(polar(radius, -sector))
            for angle in range(-sector + 1, sector + 1):
                path.lineTo(polar(radius, angle))
            painter.setPen(QPen(QColor("#386353" if radius == self.profile.limit else "#234a40"), 1.1))
            painter.drawPath(path)
            painter.setPen(QColor("#a1c8b9"))
            label = distance_label(radius, self.profile)
            pos = polar(radius, -sector)
            width = painter.fontMetrics().horizontalAdvance(label)
            rect = QRectF(pos.x() - width - 15, pos.y() - 7, width + 3, 18)
            if bounds.contains(rect) and not any(rect.intersects(r) for r in labels):
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
                labels.append(rect)
        for angle in sorted({-sector, sector, *range(-(sector // 10) * 10, sector + 1, 10)}):
            outside = abs(angle) == sector
            painter.setPen(QPen(QColor("#386353" if outside else "#19382e"), 1.1))
            painter.drawLine(origin, polar(self.profile.limit, angle))
            if angle % 20 == 0 or outside:
                painter.setPen(QColor("#a1c8b9"))
                label = f"{angle:+d}°" if angle else "0°"
                pos = polar(self.profile.limit, angle)
                width = painter.fontMetrics().horizontalAdvance(label) + 6
                rect = QRectF(pos.x() - width / 2, pos.y() - 28, width, 18)
                if bounds.contains(rect) and not any(rect.intersects(r) for r in labels):
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
                    labels.append(rect)

        if scene is not None:
            if self.source != Source.SONAR:
                painter.setPen(QPen(QColor("#8872cbb1"), 1.7))
                previous = None
                for x, y, _ in scene.outline:
                    if not math.isfinite(x):
                        previous = None
                        continue
                    point = xy(x, y)
                    if previous is not None and (point - previous).manhattanLength() < scale * self.profile.limit * 0.25:
                        painter.drawLine(previous, point)
                    previous = point
                if not scene.background_ready:
                    self._points(painter, scene.lidar, xy, "#9047ba99", 2.4)
            if self.source == Source.SONAR:
                self._points(painter, scene.sonar_reference, xy, "#7066aa9c", 2.4)
                self._points(painter, scene.sonar, xy, SONAR_COLOR, 2.8)

        if beam is not None and abs(beam) <= sector:
            painter.setPen(QPen(QColor("#5077ffd7"), 5))
            painter.drawLine(origin, polar(self.profile.limit, beam))
            painter.setPen(QPen(QColor("#84ffdc"), 1.35))
            painter.drawLine(origin, polar(self.profile.limit, beam))

        if scene is not None and self.source != Source.SONAR:
            # Show only one transverse span per track; depth is not a measured diameter.
            calls = []
            for marker in scene.markers:
                if not marker.visible:
                    continue
                x, y, _ = marker.center
                distance = math.hypot(x, y)
                if not math.isfinite(distance):
                    continue
                point = xy(x, y)
                span = max(0., float(getattr(marker, "width_m", 0.)))
                track = getattr(marker, "track_id", 0)
                offset = QPointF(y, x) * (0.5 * span * scale / max(distance, 1e-6))
                left, right = point - offset, point + offset
                painter.save()
                painter.setClipPath(wedge)
                # Open measured arcs must never be filled using an inherited brush.
                painter.setBrush(Qt.BrushStyle.NoBrush)
                contour = getattr(marker, "contour", None)
                if contour is not None:
                    path = QPainterPath(xy(*contour[0,:2]))
                    for vertex in contour[1:]:
                        path.lineTo(xy(*vertex[:2]))
                    for color, thickness in (("#48ff6c73", 9), (TARGET_COLOR, 2.5)):
                        pen = QPen(QColor(color), thickness)
                        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                        if not marker.locked:
                            pen.setStyle(Qt.PenStyle.DotLine)
                        painter.setPen(pen)
                        painter.drawPath(path)
                    labels.append(path.boundingRect().adjusted(-6,-6,6,6))
                elif span > 0:
                    for color, thickness in (("#48ff6c73", 9), (TARGET_COLOR, 2.5)):
                        pen = QPen(QColor(color), thickness)
                        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                        painter.setPen(pen)
                        painter.drawLine(left, right)
                painter.restore()
                painter.setPen(QPen(QColor("#8aff737b"), 1.2))
                painter.setBrush(QColor("#28ff5e67"))
                painter.drawEllipse(point, 13., 13.)
                painter.setBrush(QColor(TARGET_COLOR))
                painter.setPen(QPen(QColor("#ffe1d8"), 1.6))
                painter.drawEllipse(point, 5.2, 5.2)
                labels.append(QRectF(left, right).normalized().adjusted(-8, -8, 8, 8))
                text = distance_label(distance, self.profile)
                if track:
                    text = f"#{track}   {text}"
                if self.source == Source.HYBRID and marker.echo_confirmed:
                    text += " · Эхо"
                if not marker.locked:
                    text += "   сбор контура"
                elif span >= .01:
                    text += f"   ≈{round(100 * span)} см шир. · зона {max(2, round(10 * distance))} см"
                calls.append((distance, point, text))
            for _, point, text in sorted(calls, key=lambda item: item[0]):
                self._marker_label(painter, point, text, labels, bounds)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#79e1bf"))
        painter.drawEllipse(origin, 4, 4)

    @staticmethod
    def _marker_label(painter, center, text, occupied, bounds):
        width = painter.fontMetrics().horizontalAdvance(text) + 20
        height = painter.fontMetrics().height() + 10
        preferred = 1 if center.x() < bounds.center().x() else -1
        for row in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            for side in (preferred, -preferred):
                left = center.x() + 20 if side > 0 else center.x() - 20 - width
                left = max(bounds.left(), min(left, bounds.right() - width))
                top = center.y() - 44 + row * (height + 5)
                rect = QRectF(left, top, width, height)
                if not bounds.contains(rect) or any(rect.intersects(r) for r in occupied):
                    continue
                occupied.append(rect.adjusted(-3, -3, 3, 3))
                anchor = QPointF(max(rect.left(), min(center.x(), rect.right())),
                                 max(rect.top(), min(center.y(), rect.bottom())))
                painter.setPen(QPen(QColor("#bf656b"), 1))
                painter.drawLine(center, anchor)
                painter.setBrush(QColor("#301d22"))
                painter.drawRoundedRect(rect, 6, 6)
                painter.setPen(QColor("#ffe5e4"))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                return

    @staticmethod
    def _points(painter, points, project, color, size) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        for x, y, _ in points:
            painter.drawEllipse(project(x, y), size, size)


def _rgba(hex_color: str, opacity: float = 1.0) -> tuple[float, float, float, float]:
    color = QColor(hex_color)
    return color.redF(), color.greenF(), color.blueF(), opacity


class RoomView(gl.GLViewWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBackgroundColor("#081715")
        self.source = Source.HYBRID
        self.scene: Scene | None = None
        self.grid = gl.GLGridItem()
        self.grid.setColor((66, 128, 111, 105))
        self.grid.setDepthValue(-20)
        self.addItem(self.grid)
        self.static = self._scatter(LIDAR_COLOR, 4, 0.74)
        self.sonar = self._scatter(SONAR_COLOR, 7, 0.68)
        self.absorber = self._scatter(ABSORBER_COLOR, 10)
        self.foreground = self._scatter(TARGET_COLOR, 5, 0.96)
        self.targets = self._scatter(TARGET_COLOR, 10)
        self.lidar_beam = gl.GLLinePlotItem(pos=EMPTY, color=_rgba(LIDAR_COLOR, 0.32), mode="lines")
        self.sonar_beam = gl.GLLinePlotItem(pos=EMPTY, color=_rgba(SONAR_COLOR, 0.32), mode="lines")
        self.addItem(self.lidar_beam)
        self.addItem(self.sonar_beam)
        self.setToolTip("Перетаскивание — поворот, колесо — масштаб, двойной щелчок — исходный вид")
        self.spans = gl.GLLinePlotItem(pos=EMPTY, color=_rgba(TARGET_COLOR), mode="lines")
        self.addItem(self.spans)
        self.reset_camera()

    def reset_camera(self) -> None:
        self.setCameraPosition(elevation=27, azimuth=-67)
        self.set_range(self.scene.range if self.scene is not None else RangeProfile.for_cm(400))

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_camera()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    @staticmethod
    def _height_colors(points: np.ndarray, limit: float) -> np.ndarray:
        # Fixed relative scale avoids flashing when high or low points enter the frame.
        z = np.clip((points[:, 2] - .045) / limit * 1.7 + .25, 0, 1)
        return np.column_stack((.18 + .59 * z, .57 + .39 * z, .94 - .36 * z,
                                np.full(len(z), .87))).astype(np.float32)


    def _scatter(self, color: str, size: int, opacity: float = 1.0) -> gl.GLScatterPlotItem:
        item = gl.GLScatterPlotItem(pos=EMPTY, color=_rgba(color, opacity), size=size, pxMode=True)
        item.setGLOptions("translucent")
        self.addItem(item)
        return item

    def set_range(self, profile: RangeProfile) -> None:
        meters = profile.limit
        self.grid.setSize(2 * meters, 1.6 * meters, 1)
        self.grid.setSpacing(profile.ring_step, profile.ring_step, 1)
        self.grid.resetTransform()
        self.grid.translate(0, 0.45 * meters, 0)
        self.setCameraPosition(pos=QVector3D(0, 0.36 * meters, 0.08 * meters),
                               distance=1.75 * meters)

    def set_source(self, source: Source) -> None:
        self.source = source
        if self.scene is not None:
            self.set_scene(self.scene)

    def set_scene(self, scene: Scene) -> None:
        if self.scene is None or scene.range != self.scene.range:
            self.set_range(scene.range)
        self.scene = scene
        points = scene.lidar if self.source != Source.SONAR else scene.sonar_reference
        self.static.setData(pos=points, color=self._height_colors(points, scene.range.limit))
        self.sonar.setData(pos=scene.sonar if self.source == Source.SONAR else EMPTY)
        self.absorber.setData(pos=scene.absorber if self.source == Source.HYBRID else EMPTY)
        targets = [marker.center for marker in scene.markers if marker.visible and not scene.background_ready]
        # Emphasise isolated measured returns without adding synthetic geometry.
        cloud = scene.foreground if self.source != Source.SONAR else EMPTY
        sizes = np.full(len(cloud), 5, dtype=np.float32)
        if scene.background_ready and len(cloud):
            for marker in scene.markers:
                if not marker.visible:
                    continue
                distance = np.linalg.norm(cloud - marker.center, axis=1)
                radius = min(.20, .025 + .09*np.linalg.norm(marker.center))
                if 0 < np.count_nonzero(distance <= radius) <= 3:
                    sizes[distance.argmin()] = 11
        self.foreground.setData(pos=cloud, size=sizes)
        self.targets.setData(pos=np.asarray(targets).reshape(-1, 3) if self.source != Source.SONAR else EMPTY)
        spans = []
        if self.source != Source.SONAR and not scene.background_ready:
            for marker in scene.markers:
                if not marker.visible:
                    continue
                x, y, _ = marker.center
                width = getattr(marker, "width_m", 0.)
                if width > 0:
                    offset = np.array([y, -x, 0.]) * (.5 * width / max(math.hypot(x, y), 1e-6))
                    spans.extend((marker.center - offset, marker.center + offset))
        self.spans.setData(pos=np.asarray(spans).reshape(-1, 3))
        self.lidar_beam.setData(pos=self._edges(scene.cone) if self.source != Source.SONAR else EMPTY)
        self.sonar_beam.setData(pos=self._edges(scene.sonar_cone) if self.source != Source.LIDAR else EMPTY)

    @staticmethod
    def _edges(cone: np.ndarray) -> np.ndarray:
        if not len(cone):
            return EMPTY
        tip, rim = cone[0], cone[1:]
        sides = np.stack((np.broadcast_to(tip, rim.shape), rim), axis=1).reshape(-1, 3)
        ring = np.stack((rim, np.roll(rim, -1, axis=0)), axis=1).reshape(-1, 3)
        return np.vstack((sides, ring))

