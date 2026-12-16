"""Feed synthetic raw depth frames through the complete room model."""
from dataclasses import replace
import unittest
import numpy as np
from scanner_app.model import ScannerModel
from scanner_app.protocol import Flags
from test_radar_calibration import frame

class RoomDemo(unittest.TestCase):
    def test_empty_room_then_fragmented_object(self):
        for cm in [35,60,400]:
            model = ScannerModel()
            model.set_range(cm)
            now = 0.
            for sweep,direction in [(1,1),(2,-1)]:
                for slot in (range(29) if direction==1 else reversed(range(29))):
                    now += .15
                    model.ingest(frame(sweep,direction,slot),now)
            now += .15
            model.ingest(frame(3,1,0),now)
            self.assertIsNone(model.calibration)
            self.assertFalse(model.snapshot(now).markers)
            for slot in (13,14,15):
                f = frame(3,1,slot)
                image = f.depth_mm.copy()
                image[1:6:2,3:5] = 300
                now += .15
                model.ingest(replace(f,depth_mm=image),now)
            tracked = [m for m in model.snapshot(now).markers if m.visible]
            self.assertEqual(len(tracked),1,cm)
            self.assertAlmostEqual(tracked[0].center[1],.30,delta=.015)
            self.assertTrue(.045 < tracked[0].width_m < .09)
