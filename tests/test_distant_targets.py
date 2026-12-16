"""Synthetic sparse returns in room coordinates; no hardware needed."""
import unittest
from dataclasses import replace
import numpy as np
from scanner_app.detection import Background
from scanner_app.model import ScannerModel
from scanner_app.protocol import Mode, SensorSource, Flags, SonarState
from test_radar_calibration import frame


class DistantTargets(unittest.TestCase):
    def setup_room(self, mode, source=SensorSource.HYBRID, wall=2400):
        self.m = ScannerModel()
        self.m.select_mode(mode)
        self.m.set_source(source)
        self.m.set_range(400)
        self.wall = wall
        bg = Background()
        bg.depth.fill(wall/1000)
        bg.calibrated = True
        if mode == Mode.RADAR:
            self.m.calibration = None
            self.m.background = bg
        else:
            self.m.scan_background[0] = bg
            self.m.spatial_ready = True

    def feed(self, n, slot, cols, mm=1500, echo=None, cached=False):
        f = frame(3,1,slot)
        t = 1000000+n*150000
        depth = np.full((8,8), self.wall, dtype=np.int16)
        for col in cols:
            depth[3,col] = mm
        f = replace(f,mode=self.m.mode,time_us=t,depth_mm=depth)
        if echo is not None:
            f = replace(f, sonar_state=SonarState.ECHO, sonar_mm=echo,
                        sonar_yaw=f.yaw,sonar_us=999000 if cached else t-1000,
                        flags=f.flags | Flags.SONAR_SAME_SWEEP)
        self.m.ingest(f,t/1e6)
        return self.m.snapshot(t/1e6)

    def test_one_cell_two_independent_echoes(self):
        for mode in Mode.RADAR, Mode.SCAN3D:
            self.setup_room(mode)
            self.assertFalse(self.feed(0,14,[3],echo=1500).markers)
            s = self.feed(1,14,[3],echo=1500)
            self.assertEqual(len(s.markers),1)
            self.assertTrue(s.markers[0].echo_confirmed)
            self.assertEqual(len(s.foreground),1)

    def test_moving_head_same_target_different_pixels_without_sonar(self):
        for mode in Mode.RADAR, Mode.SCAN3D:
            self.setup_room(mode,SensorSource.LIDAR)
            self.feed(0,13,[3])
            s = self.feed(1,15,[4])
            self.assertEqual(len(s.markers),1)
            self.assertTrue(len(s.foreground))
            self.assertFalse(s.markers[0].echo_confirmed)

    def test_fixed_pixel_and_stale_or_unrelated_echo_rejected(self):
        for mode in Mode.RADAR, Mode.SCAN3D:
            for echo,cached in ((None,False),(1500,True),(900,False)):
                self.setup_room(mode)
                for n in range(5):
                    s = self.feed(n,14,[3],echo=echo,cached=cached)
                    self.assertFalse(s.markers)
                    self.assertFalse(len(s.foreground))

    def test_scale_does_not_hide_object_8cm_in_front_of_wall(self):
        self.setup_room(Mode.RADAR,wall=1080)
        self.feed(0,14,[3,4],mm=1000,echo=1000)
        s = self.feed(1,14,[3,4],mm=1000,echo=1000)
        self.assertEqual(len(s.markers),1)

    def test_two_distinct_small_items_in_one_pass(self):
        self.setup_room(Mode.RADAR,SensorSource.LIDAR)
        self.feed(0,13,[1,5])
        s = self.feed(1,15,[2,6])
        self.assertEqual(len(s.markers),2)

    def test_clear_history_on_room_capture(self):
        self.setup_room(Mode.RADAR)
        self.feed(0,14,[3],echo=1500)
        self.m.remember_room()
        self.assertFalse(self.m.foreground.recent)
