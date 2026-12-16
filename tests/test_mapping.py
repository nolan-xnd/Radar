from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scanner_app.model import ScannerModel
from scanner_app.protocol import Mode, Flags
from test_radar_calibration import frame

class MappingTest(unittest.TestCase):
    def test_scans_height_and_exports_confirmed_points(self):
        model=ScannerModel()
        model.select_mode(Mode.SCAN3D)
        model.set_range(150)
        for i,pitch in enumerate((0,5,10,15)):
            f=replace(frame(i+1,1,14),mode=Mode.SCAN3D,pitch=pitch)
            model.ingest(f,2*i+1)
            model.ingest(f,2*i+1.1)
        scene=model.snapshot(10.)
        self.assertGreater(scene.confirmed_voxels,20)
        self.assertGreater(np.ptp(scene.lidar[:,2]),.1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"room.ply"
            n=model.export(path)
            content=path.read_text().splitlines()
            self.assertIn(f"element vertex {n}",content)
            self.assertEqual(len(content)-content.index("end_header")-1,n)
        model.clear_3d()
        self.assertEqual(model.snapshot(11.).confirmed_voxels,0)

    def test_unsettled_pose_does_not_pollute_cloud(self):
        model=ScannerModel()
        model.select_mode(Mode.SCAN3D)
        f=replace(frame(1,1,14,pose_valid=False),mode=Mode.SCAN3D)
        model.ingest(f,1.)
        self.assertEqual(len(model.snapshot(2.).lidar),0)
