from dataclasses import replace
import unittest
import numpy as np
from scanner_app.model import ScannerModel
from scanner_app.protocol import Flags, Mode, SensorSource, SonarState
from test_radar_calibration import frame

class RoomCaptureTest(unittest.TestCase):
    def setUp(self):
        self.model = ScannerModel()
        self.now = 0.
        self.seq = 0

    def feed(self, sweep, direction, slot, *, pitch=0, sonar=False, mm=1000, valid=True, mode=Mode.RADAR):
        self.seq += 1
        self.now += .15
        f = frame(sweep, direction, slot, pose_valid=valid)
        f = replace(f, mode=mode, pitch=pitch, time_us=self.seq*100000,
                    depth_mm=np.full((8,8),mm,dtype=np.int16))
        if sonar:
            f = replace(f, flags=f.flags | Flags.SONAR_SAME_SWEEP, sonar_us=f.time_us,
                        sonar_state=SonarState.ECHO, sonar_mm=mm,
                        sonar_yaw=f.yaw, sonar_pitch=pitch,
                        depth_mm=np.zeros((8,8), dtype=np.int16),
                        target_status=np.zeros((8,8), dtype=np.uint8))
        self.model.ingest(f,self.now)

    def complete_pass(self, sweep, direction, **kwargs):
        for slot in (range(29) if direction==1 else reversed(range(29))):
            self.feed(sweep,direction,slot,**kwargs)

    def test_sonar_background_rejects_wall_and_keeps_new_echo(self):
        self.model.set_source(SensorSource.SONAR)
        self.model.remember_room()
        self.complete_pass(1,1,sonar=True)
        self.complete_pass(2,-1,sonar=True)
        self.feed(3,1,0,sonar=True)
        scene=self.model.snapshot(self.now)
        self.assertTrue(scene.background_ready)
        self.assertIsNone(scene.calibration_passes)
        self.assertEqual(len(scene.sonar),0)
        self.assertGreater(len(scene.sonar_reference),0)
        self.feed(3,1,14,sonar=True,mm=400)
        self.assertEqual(len(self.model.snapshot(self.now).sonar),1)
        self.feed(3,1,14,sonar=True,mm=1000)
        self.assertEqual(len(self.model.snapshot(self.now).sonar),0)

    def test_3d_capture_requires_all_six_layers(self):
        self.model.select_mode(Mode.SCAN3D)
        self.model.remember_room()
        for i,pitch in enumerate((-5,0,5,10,15,20),1):
            # Settling frame with the old angle must not select the slice.
            self.feed(i,1,0,pitch=pitch-5,valid=False,mode=Mode.SCAN3D)
            self.complete_pass(i,1 if i%2 else -1,pitch=pitch,mode=Mode.SCAN3D)
            self.assertFalse(self.model.snapshot(self.now).background_ready)
        self.feed(7,1,0,pitch=15,mode=Mode.SCAN3D)
        scene=self.model.snapshot(self.now)
        self.assertTrue(scene.background_ready)
        self.assertIsNone(scene.calibration_passes)
        self.assertEqual(len(self.model.scan_background),6)
        self.assertGreater(len(scene.lidar),0)
        self.model.remember_room()
        self.assertFalse(self.model.snapshot(self.now).background_ready)
        self.assertEqual(self.model.snapshot(self.now).calibration_passes,0)

    def test_sonar_3d_background_is_separate(self):
        self.model.set_source(SensorSource.SONAR)
        self.model.select_mode(Mode.SCAN3D)
        self.model.remember_room()
        for i,pitch in enumerate((-5,0,5,10,15,20),1):
            self.complete_pass(i,1 if i%2 else -1,pitch=pitch,sonar=True,mode=Mode.SCAN3D)
        self.feed(7,1,0,pitch=15,sonar=True,mode=Mode.SCAN3D)
        self.assertTrue(self.model.snapshot(self.now).background_ready)
        self.model.select_mode(Mode.RADAR)
        self.assertFalse(self.model.snapshot(self.now).background_ready)

    def test_partial_pass_does_not_finish(self):
        self.model.set_source(SensorSource.SONAR)
        self.model.remember_room()
        for slot in range(10,18):
            self.feed(1,1,slot,sonar=True)
        self.feed(2,-1,28,sonar=True)
        self.assertEqual(self.model.snapshot(self.now).calibration_passes,0)
