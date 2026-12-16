import unittest
from dataclasses import replace
import numpy as np
from scanner_app.model import ScannerModel
from test_radar_calibration import frame

class TableTop(unittest.TestCase):
    def test_book_and_cup_without_background(self):
        for cols in (slice(1,7),slice(3,5)):
            model=ScannerModel()
            model.direct=True
            model.set_range(60)
            for i,slot in enumerate((13,14,15)):
                f=frame(1,1,slot)
                image=np.full((8,8),1200)
                image[2:6,cols]=300
                model.ingest(replace(f,depth_mm=image),i*.2)
            scene=model.snapshot(.4)
            self.assertIsNone(scene.calibration_passes)
            self.assertEqual(len([m for m in scene.markers if m.visible]),1)
            self.assertIn("отклик",scene.lidar_status)

    def test_new_returns_in_holes(self):
        m=ScannerModel()
        m.set_range(60)
        for sweep,d in ((1,1),(2,-1)):
            for slot in range(29):
                f=frame(sweep,d,slot)
                status=f.target_status.copy()
                status[2:6,3:5]=0
                m.ingest(replace(f,target_status=status),sweep*10+slot*.2)
        for slot in (13,14,15):
            f=frame(3,1,slot)
            image=f.depth_mm.copy()
            image[2:6,3:5]=300
            m.ingest(replace(f,depth_mm=image),30+slot*.2)
        self.assertEqual(len([a for a in m.snapshot(33).markers if a.visible]),1)

    def test_isolated_noise(self):
        m=ScannerModel()
        m.direct=True
        m.set_range(60)
        for i in range(4):
            image=np.full((8,8),1300)
            image[3,3]=300
            m.ingest(replace(frame(1,1,14),depth_mm=image),i*.2)
        self.assertFalse(m.snapshot(.6).markers)
