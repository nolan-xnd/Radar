from dataclasses import replace
import unittest

import numpy as np

from scanner_app.detection import Background
from scanner_app.model import ScannerModel
from scanner_app.protocol import Mode, SensorSource
from test_radar_calibration import frame


class ForegroundCloudTest(unittest.TestCase):
    def setUp(self):
        self.model = ScannerModel()
        self.now = 0.
        self.model.set_range(150)

    def feed(self, mm, slot=14, pitch=0, valid=True):
        self.now += .15
        f = replace(frame(3, 1, slot, pose_valid=valid),
                    mode=self.model.mode, pitch=pitch,
                    time_us=round(self.now*1e6), depth_mm=mm)
        self.model.ingest(f, self.now)
        return self.model.snapshot(self.now)

    def setup_reference(self, mode):
        self.model.select_mode(mode)
        self.model.set_range(150)
        self.wall = np.full((8, 8), 1250, dtype=np.int16)
        ref = Background()
        ref.depth.fill(1.25)
        ref.calibrated = True
        if mode == Mode.RADAR:
            self.model.calibration = None
            self.model.background = ref
        else:
            self.model.scan_background[0] = ref
            # Populate the static map before freezing it.
            self.feed(self.wall)
            self.feed(self.wall)
            self.model.spatial_ready = True
        return ref

    def test_surface_points_in_both_modes_not_only_centroid(self):
        for mode in (Mode.RADAR, Mode.SCAN3D):
            with self.subTest(mode=mode):
                self.setUp()
                ref = self.setup_reference(mode)
                self.feed(self.wall)
                obj = self.wall.copy()
                obj[1:7, 2:6] = 550
                self.assertEqual(len(self.feed(obj).foreground), 0)
                scene = self.feed(obj)
                self.assertGreaterEqual(len(scene.foreground), 4 if mode == Mode.RADAR else 6)
                self.assertTrue(np.all(np.linalg.norm(scene.foreground, axis=1) < .75))
                self.assertFalse(np.any(np.linalg.norm(scene.lidar, axis=1) < .75))
                self.assertTrue(np.all(ref.depth == 1.25))
                self.assertEqual(len(self.feed(self.wall).foreground), 0)

    def test_single_zone_noise_never_builds_surface(self):
        for mode in (Mode.RADAR, Mode.SCAN3D):
            with self.subTest(mode=mode):
                self.setUp()
                self.setup_reference(mode)
                noise = self.wall.copy()
                noise[2,3] = 500
                for _ in range(4):
                    self.assertEqual(len(self.feed(noise).foreground), 0)

    def test_unsettled_frame_does_not_confirm_and_reset_clears(self):
        self.setup_reference(Mode.SCAN3D)
        obj = self.wall.copy()
        obj[1:7, 2:6] = 550
        self.feed(obj, valid=False)
        self.assertEqual(len(self.feed(obj).foreground), 0)
        self.assertGreater(len(self.feed(obj).foreground), 0)
        self.model.remember_room()
        self.assertEqual(len(self.model.snapshot(self.now).foreground), 0)

    def test_foreground_expires_when_not_revisited(self):
        self.setup_reference(Mode.RADAR)
        obj = self.wall.copy()
        obj[1:7,2:6] = 550
        self.feed(obj)
        self.assertGreater(len(self.feed(obj).foreground), 0)
        self.assertEqual(len(self.model.snapshot(self.now+16).foreground), 0)

    def test_adjacent_poses_build_surface_and_removal_clears(self):
        self.setup_reference(Mode.SCAN3D)
        obj = self.wall.copy()
        obj[1:7,2:6] = 550
        self.feed(obj, slot=13)
        self.feed(obj, slot=14)
        scene = self.feed(obj, slot=15)
        self.assertGreater(len(scene.foreground), 10)
        for slot in (13, 14, 15):
            scene = self.feed(self.wall, slot=slot)
        self.assertEqual(len(scene.foreground), 0)

    def test_spatial_layers_do_not_overwrite_each_other(self):
        ref = self.setup_reference(Mode.SCAN3D)
        self.model.scan_background[500] = ref
        obj = self.wall.copy()
        obj[1:7,2:6] = 550
        for pitch in (0, 5):
            self.feed(obj, pitch=pitch)
            scene = self.feed(obj, pitch=pitch)
        self.assertGreater(np.ptp(scene.foreground[:,2]), .10)
        self.feed(self.wall, pitch=0)
        self.assertGreater(len(self.model.snapshot(self.now).foreground), 0)
        self.feed(self.wall, pitch=5)
        self.assertEqual(len(self.model.snapshot(self.now).foreground), 0)

    def test_near_wall_requires_three_free_observations(self):
        self.setup_reference(Mode.SCAN3D)
        obj = self.wall.copy()
        obj[1:7,2:6] = 1100
        self.feed(obj)
        initial = len(self.feed(obj).foreground)
        self.assertGreater(initial, 0)
        self.assertEqual(len(self.feed(self.wall).foreground), initial)
        self.assertEqual(len(self.feed(self.wall).foreground), initial)
        self.assertEqual(len(self.feed(self.wall).foreground), 0)

    def test_neighbor_ray_removes_far_object_without_waiting_for_exact_pose(self):
        self.setup_reference(Mode.SCAN3D)
        obj = self.wall.copy()
        obj[1:7,2:6] = 550
        self.feed(obj)
        initial = len(self.feed(obj).foreground)
        self.assertGreater(initial, 0)
        scene = self.feed(self.wall, slot=15)
        self.assertLess(len(scene.foreground), initial)

    def test_occlusion_is_not_evidence_of_removal(self):
        self.setup_reference(Mode.SCAN3D)
        obj = self.wall.copy()
        obj[1:7,2:6] = 550
        self.feed(obj)
        initial = len(self.feed(obj).foreground)
        closer = self.wall.copy()
        closer[1:7,2:6] = 300
        self.assertGreaterEqual(len(self.feed(closer).foreground), initial)
