"""Synthetic range images, not physical accuracy measurements."""
import unittest
import numpy as np

from scanner_app.detection import Detection, Tracker, group_zones
from scanner_app.geometry import RangeProfile, Scan, RAYS, RADIAL_FACTOR


def scene(meters=0.30):
    depth = np.full((8, 8), meters)
    origin = np.array([0., 0., .0675])
    return Scan(depth, np.ones_like(depth, dtype=bool), origin + depth[..., None] * RAYS,
                depth * RADIAL_FACTOR, origin, np.empty((0, 3)), None)


class ObjectsTest(unittest.TestCase):
    def test_fragmented_can_at_different_display_ranges(self):
        for cm in (60, 150, 400):
            with self.subTest(cm=cm):
                profile = RangeProfile.for_cm(cm)
                tracker = Tracker()
                ids = set()
                for n in range(6):
                    scan = scene(0.30 + 0.003 * (-1)**n)
                    mask = np.zeros((8, 8), dtype=bool)
                    for r in (1, 3, 5):
                        mask[r, 3:5] = True
                    ds = group_zones(mask, mask, scan, profile)
                    self.assertEqual(len(ds), 3)
                    tracker.update(ds, scan, profile, n * .15, near_radar=profile.step_radar)
                    if n:
                        markers = tracker.markers(n * .15, near_radar=profile.step_radar)
                        self.assertEqual(len(markers), 1)
                        self.assertTrue(.05 < markers[0].width_m < .08)
                        ids.add(markers[0].track_id)
                self.assertEqual(len(ids), 1)

    def test_two_objects_and_order_independent_id(self):
        profile = RangeProfile.for_cm(400)
        tracker = Tracker()
        scan = scene()
        points = [Detection(np.array((x, .30, z)), True, True)
                  for x in (-.07, .07) for z in (.03, .07, .13)]
        for n in range(4):
            tracker.update(points[::(-1)**n], scan, profile, n * 0.20)
            ids = [m.track_id for m in sorted(tracker.markers(n * .20), key=lambda m: m.center[0])]
            self.assertEqual(ids, [1, 2])

    def test_same_object_alternating_top_bottom(self):
        tracker = Tracker()
        profile = RangeProfile.for_cm(400)
        for n in range(6):
            target = Detection(np.array((.01 * (-1)**n, .30, .02 if n % 2 else .20)), True, True)
            tracker.update([target], scene(), profile, n * .20)
            self.assertEqual([m.track_id for m in tracker.markers(n * .20)], [1])
        self.assertFalse(tracker.markers(10.))
