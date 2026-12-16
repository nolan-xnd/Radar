"""Front surfaces in fixed scanner XY coordinates, not inferred rear faces."""
from collections import deque
import numpy as np


def outline(samples):
    if len(samples) < 2:
        return None
    xyz = np.vstack(samples)
    frames = np.repeat(np.arange(len(samples)), [len(a) for a in samples])
    # Each scan has multiple rows. Collapse them to one vote per bearing per frame.
    angle = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1]))
    bins = np.rint(angle / 3).astype(int)
    points = []
    for k in np.unique(bins):
        selected = bins == k
        if np.unique(frames[selected]).size < 2:
            # 3-degree samples interlace on alternate motor steps.
            selected = np.abs(angle - 3*k) <= 3.2
            if np.unique(frames[selected]).size < 2:
                continue
        points.append(np.median(xyz[selected], axis=0))
    if len(points) < 2:
        return None
    points = np.array(points)
    center = np.median(points, axis=0)
    axis = np.array([center[1], -center[0]])
    axis /= max(np.linalg.norm(axis), 1e-6)
    # Reject isolated ends; never connect distant islands.
    gaps = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    groups = np.split(points, np.where(gaps > max(.035, .16*np.linalg.norm(center[:2])))[0]+1)
    line = max(groups, key=len).copy()
    if len(line) < 2:
        return None
    if len(line) >= 5:
        line[1:-1] = (line[:-2] + 2*line[1:-1] + line[2:]) / 4
    center = np.median(line, axis=0)
    # Keep edge extrapolation bounded: at long distance the old angular pad
    # inflated measured width by several centimetres. No inferred back face.
    pad = min(.008, .026 * np.linalg.norm(center[:2]))
    line[0,:2] -= pad*axis
    line[-1,:2] += pad*axis
    width = float(np.ptp(line[:, :2] @ axis))
    if width < .015:
        return None
    return center, width, line


class Surface:
    def __init__(self):
        self.samples = deque(maxlen=64)
        self.history = deque(maxlen=3)
        self.fixed = None
        self.preview = None
        self.misses = 0

    def add(self, points):
        self.samples.append(points)
        if self.fixed is None:
            estimate = outline(self.samples)
            if estimate is not None:
                self.preview = estimate

    def finish(self):
        shape = outline(self.samples)
        self.samples.clear()
        self.preview = None
        if shape is None:
            self.misses += 1
            return
        self.misses = 0
        self.history.append(shape)
        # Keep one coherent measured contour, not an envelope of all-time extremes.
        typical = np.median([s[1] for s in self.history])
        self.fixed = min(self.history, key=lambda s: abs(s[1]-typical))
