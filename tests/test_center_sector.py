import unittest
import time
from unittest.mock import Mock

import numpy as np

from scanner_app.detection import RoomCalibration, sector_bins, STEPS_PER_POSITION
from scanner_app.geometry import Geometry
from scanner_app.protocol import SerialLink, Mode, BoardStatus, Health, Flags
from scanner_app.worker import ScannerThread
from test_radar_calibration import frame
from dataclasses import replace


class CenterSectorTest(unittest.TestCase):
    def test_protocol(self):
        link = SerialLink.__new__(SerialLink)
        link._serial = Mock()
        link.set_mode(Mode.RADAR, 1, radar_tilt=165, sector=20)
        link._serial.write.assert_called_once_with(b"\nMODE:RADAR 1 165 20\n")
        link._serial.reset_mock()
        link.set_mode(Mode.SCAN3D, 2, sector=25)
        link._serial.write.assert_called_once_with(b"\nMODE:SCAN3D 2 25\n")
        link._serial.reset_mock()
        link.set_center(123)
        link._serial.write.assert_called_once_with(b"\nCENTER 123\n")
        link._serial.reset_mock()
        link.pause()
        link._serial.write.assert_called_once_with(b"\nSTOP\n")
        with self.assertRaises(ValueError):
            link.set_mode(Mode.RADAR, 3, sector=60)

    def test_calibration_narrow_sector(self):
        c = RoomCalibration(sector=20)
        geom = Geometry()
        bins = sector_bins(20)
        for sweep, direction in ((1, 1), (2, -1)):
            slots = range(2*bins+1) if direction == 1 else reversed(range(2*bins+1))
            for slot in slots:
                steps = (slot-bins)*STEPS_PER_POSITION
                f = replace(frame(sweep, direction, 14), steps=steps, yaw=steps*360/4096, pitch=10)
                c.update(f, geom.project(f, 4))
        f = frame(3, 1, 14)
        b = c.update(f, geom.project(f, 4))
        self.assertIsNotNone(b)
        self.assertEqual(b.positions, 2*bins+1)
        self.assertEqual(b.pitch[0, bins], 10)

    def test_quick_start_and_resume_without_rezero(self):
        w = ScannerThread()
        w._port = "mock"
        w._link = Mock()
        idle = BoardStatus(42, 0, Mode.IDLE, Health.READY, False, 0)
        for boot in (42,42,43):
            w._accept(replace(idle, boot=boot), time.monotonic())
            w._sync_motion_state()
            self.assertEqual(w._motion_reported, "ready")
            self.assertFalse(w._running)
            self.assertEqual(w._radar_tilt,160)
            w._apply("start", None)
            self.assertTrue(w._running)
            w._link.read.return_value = []
            w._communicate(time.monotonic())
            w._link.set_mode.assert_called()
            w._link.set_center.assert_not_called()
            w._apply("pause", None)
            self.assertFalse(w._running)

    def test_manual_center_still_requires_acknowledgement(self):
        w = ScannerThread()
        w._port = "mock"
        w._link = Mock()
        w._boot = 1
        w._board = BoardStatus(1, 0, Mode.IDLE, Health.READY, False, 0)
        with self.assertRaises(ValueError):
            w._apply("start", None)
        w._apply("center", None)
        with self.assertRaises(ValueError):
            w._apply("start", None)
        w._accept(BoardStatus(1, w._command, Mode.IDLE, Health.READY, False, 0), time.monotonic())
        w._apply("start", None)
        self.assertTrue(w._running)
        with self.assertRaises(ValueError):
            w._apply("sector", 20)
        w._apply("pause", None)
        self.assertFalse(w._running)
        with self.assertRaises(ValueError):
            w._apply("start", None)


if __name__ == "__main__":
    unittest.main()
