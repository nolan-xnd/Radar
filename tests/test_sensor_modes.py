import unittest
from unittest.mock import Mock
from dataclasses import replace
import numpy as np
from scanner_app.protocol import SerialLink, SensorSource, Mode, SonarState, Flags
from scanner_app.model import ScannerModel
from test_radar_calibration import frame

class SensorModesTest(unittest.TestCase):
    def test_isolated_commands(self):
        link=SerialLink.__new__(SerialLink)
        link._serial=Mock()
        link.set_mode(Mode.RADAR, 1, step_radar=True, sector=10, source=SensorSource.SONAR)
        link._serial.write.assert_called_once_with(b'\nRADAR:STEP 1\nMODE:SONAR:RADAR 1 160 10\n')
        link._serial.reset_mock()
        link.set_mode(Mode.SCAN3D, 2, sector=20, source=SensorSource.LIDAR)
        link._serial.write.assert_called_once_with(b'\nMODE:LIDAR:SCAN3D 2 20\n')

    def test_sonar_only_needs_no_lidar_or_background(self):
        model=ScannerModel()
        model.set_source(SensorSource.SONAR)
        f=replace(frame(1,1,14), sonar_us=1000, sonar_state=SonarState.ECHO,
                  sonar_mm=400, depth_mm=np.zeros((8,8),dtype=np.int16),
                  target_status=np.zeros((8,8),dtype=np.uint8),
                  flags=Flags.POSE_VALID|Flags.SONAR_SAME_SWEEP)
        model.ingest(f,1.)
        scene=model.snapshot(1.)
        self.assertIn('40.0 см',scene.echo_status)
        self.assertEqual(len(scene.sonar),1)
        self.assertEqual(len(scene.lidar),0)
        self.assertIsNone(scene.calibration_passes)
        self.assertFalse(model.hybrid)
        model.set_source(SensorSource.HYBRID)
        self.assertTrue(model.hybrid)
        self.assertEqual(len(model.snapshot(1.1).sonar),0)

if __name__ == '__main__':
    unittest.main()
