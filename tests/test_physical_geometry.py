"""Ray/plane replay: known dimensions, noiseless rays; not a physical calibration."""
from dataclasses import replace
import unittest
import numpy as np
from scanner_app.geometry import RAYS
from scanner_app.model import ScannerModel
from test_radar_calibration import frame

def run_scene(distance, centers=(0.,), width=.20):
    m=ScannerModel()
    m.set_range(150)
    now=0.
    snapshots=[]
    for sw in range(1,8):
        di=1 if sw%2 else -1
        for slot in (range(29) if di==1 else range(28,-1,-1)):
            f=frame(sw,di,slot)
            o,rot=m.geometry.lidar_pose(f.yaw,f.pitch)
            r=RAYS@rot.T
            depth=(2.-o[1])/r[...,1]
            if 3<=sw<=6:
                obj=(distance-o[1])/r[...,1]
                p=o+obj[...,None]*r
                mask=np.zeros((8,8),bool)
                for center in centers:
                    mask |= np.abs(p[...,0]-center)<width/2
                mask &= (p[...,2]>=.012)&(p[...,2]<.4)
                depth=np.where(mask,obj,depth)
            now+=.13
            m.ingest(replace(f,depth_mm=(1000*depth[::-1,::-1]).astype('int16')),now)
        snapshots.append([k for k in m.snapshot(now).markers if k.visible])
    return snapshots

class GeometryTest(unittest.TestCase):
    def test_book_width_at_three_distances_and_removal(self):
        for d in (.30,.50,1.):
            with self.subTest(d=d):
                snapshots=run_scene(d)
                self.assertFalse(snapshots[1])
                for markers in snapshots[3:6]:
                    self.assertEqual(len(markers),1)
                    self.assertAlmostEqual(markers[0].center[1],d,delta=.015)
                    self.assertAlmostEqual(markers[0].width_m,.20,delta=.025)
                self.assertFalse(snapshots[-1])

    def test_two_objects_remain_separate(self):
        snapshots=run_scene(.60,(-.17,.17),.10)
        self.assertEqual(len(snapshots[4]),2)
        self.assertFalse(snapshots[-1])
