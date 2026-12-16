from dataclasses import replace
import unittest
import numpy as np
from scanner_app.model import ScannerModel
from scanner_app.protocol import Flags, Mode, SonarState
from test_radar_calibration import frame
from scanner_app.detection import POSITIONS

def echo(f, mm=500, **kwargs):
    return replace(f, flags=f.flags | Flags.SONAR_SAME_SWEEP,
                   sonar_mm=mm, sonar_state=SonarState.ECHO,
                   sonar_us=f.time_us-1000, **kwargs)

class HybridTest(unittest.TestCase):
    def model(self):
        m=ScannerModel()
        m.direct=True
        m.set_range(60)
        return m

    def test_one_object_confirmed_by_both_sensors(self):
        m=self.model()
        m.ingest(echo(frame(1,1,14)),1.)
        markers=m.snapshot(1.).markers
        self.assertEqual(len(markers),1)
        self.assertTrue(markers[0].echo_confirmed)

    def test_mismatching_echo_cannot_confirm_target(self):
        for f in (echo(frame(1,1,14), mm=300), echo(frame(1,1,14),sonar_yaw=18)):
            m=self.model()
            m.ingest(f,1.)
            self.assertFalse(any(t.echo_confirmed for t in m.snapshot(1.).markers))

    def test_neighboring_wall_return_is_not_an_object(self):
        m=ScannerModel()
        m.set_range(300)
        m.calibration=None
        b=m.background
        b.calibrated=True
        b.depth[:]=2.
        b.depth[1,13]=1.7
        f=replace(frame(3,1,14),depth_mm=np.full((8,8),1700,dtype=np.int16))
        for t in (1.,1.15,1.30):
            m.ingest(f,t)
        self.assertFalse(m.snapshot(1.3).markers)

    def test_unknown_far_background_is_not_an_object(self):
        m=ScannerModel()
        m.calibration=None
        m.background.calibrated=True
        f=frame(3,1,14)
        for t in (1.,1.15,1.30):
            m.ingest(f,t)
        self.assertFalse(m.snapshot(1.3).markers)

    def record_room(self, m, lidar_mm, sonar_mm):
        m.direct = False
        for sweep, direction in ((1,1),(2,-1)):
            path = range(1, POSITIONS-1) if direction == 1 else range(POSITIONS-2,0,-1)
            for i, slot in enumerate(path):
                f = replace(frame(sweep,direction,slot), time_us=(sweep*100+i)*100000,
                            depth_mm=np.full((8,8),lidar_mm,dtype=np.int16))
                m.ingest(echo(f, mm=sonar_mm, sonar_yaw=f.yaw), f.time_us/1e6)
        start = replace(frame(3,1,1), time_us=30_000_000,
                        depth_mm=np.full((8,8),lidar_mm,dtype=np.int16))
        m.ingest(start,30.)
        self.assertIsNone(m.calibration)

    def sample(self,m,sweep,i,depth,sonar_mm,slot=14):
        f = replace(frame(sweep,1 if sweep%2 else -1,slot),
                    time_us=31_000_000+i*150000,
                    depth_mm=depth)
        now = f.time_us/1e6
        m.ingest(echo(f,mm=sonar_mm,sonar_yaw=f.yaw),now)
        return now,m.snapshot(now)

    def test_disagreeing_echo_does_not_remove_lidar_object(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[3:5,3:5] = 300
        for i in range(8):
            _, scene = self.sample(m,3+i//2,i,depth,420)
        self.assertTrue(len(scene.foreground))
        self.assertEqual(len([t for t in scene.markers if t.visible]),1)
        self.assertFalse(any(t.echo_confirmed for t in scene.markers))

    def test_echo_without_lidar_object_does_not_create_track(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        for i in range(8):
            _, scene = self.sample(m,3+i//2,i,depth,300)
            self.assertFalse(len(scene.foreground))
            self.assertFalse(scene.markers)

    def test_edge_object_remains_visible_under_disagreement(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[1:7,1:3] = 300
        for i in range(8):
            _, scene = self.sample(m,3+i//2,i,depth,400)
        self.assertTrue(len(scene.foreground))
        self.assertTrue(any(t.visible for t in scene.markers))

    def test_3d_foreground_is_independent_of_echo_disagreement(self):
        from scanner_app.detection import Background
        m = ScannerModel()
        m.select_mode(Mode.SCAN3D)
        m.set_range(150)
        background = Background()
        background.depth.fill(1.1)
        background.calibrated = True
        m.scan_background[0] = background
        m.spatial_ready = True
        wall = np.full((8,8),1100,dtype=np.int16)
        depth = wall.copy()
        depth[1:7,2:6] = 550
        for i in range(5):
            f = replace(frame(3,1,14), mode=Mode.SCAN3D,
                        time_us=1_000_000+i*150000,depth_mm=depth)
            m.ingest(echo(f, mm=900), 1.+i*.15)
        scene = m.snapshot(1.6)
        self.assertGreater(len(scene.foreground), 6)
        self.assertTrue(any(t.visible for t in scene.markers))
        self.assertFalse(any(t.echo_confirmed for t in scene.markers))
        for i in range(5,9):
            f = replace(frame(3,1,14), mode=Mode.SCAN3D,
                        time_us=1_000_000+i*150000,depth_mm=wall)
            m.ingest(echo(f,mm=1100),1.+i*.15)
        self.assertEqual(len(m.snapshot(2.2).foreground),0)

    def test_box_with_dropout_and_reverse_keeps_one_id(self):
        m = self.model()
        self.record_room(m,550,550)
        ids = set()
        for i,slot in enumerate((13,14,15,16,16,15,14,13)):
            f = frame(3+i//4,1 if i<4 else -1,slot)
            depth = np.full((8,8),550,dtype=np.int16)
            depth[1:7,1:7]=300
            status = f.target_status.copy()
            status[1:7,3]=0
            f = replace(f,depth_mm=depth,target_status=status,time_us=31_000_000+i*150000)
            m.ingest(echo(f,mm=300,sonar_yaw=f.yaw),31.+i*.15)
            visible = [t for t in m.snapshot(31.+i*.15).markers if t.visible]
            if i:
                self.assertEqual(len(visible),1)
                ids.add(visible[0].track_id)
        self.assertEqual(len(ids),1)

    def test_two_boxes_with_real_background_gap_stay_separate(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[1:7,1:3]=300
        depth[1:7,4:7]=300
        for i in range(6):
            _, scene = self.sample(m,3+i//3,i,depth,300)
        self.assertEqual(sum(t.visible for t in scene.markers),2)

    def test_matching_echo_does_not_promote_single_pixel(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[3,3] = 300
        for i in range(6):
            _, scene = self.sample(m,3+i//3,i,depth,300)
            self.assertFalse(scene.markers)

    def test_calibrated_echo_needs_repeated_surface(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[2:6,2:6] = 300
        _, first = self.sample(m,3,0,depth,300)
        self.assertFalse(first.markers)
        _, second = self.sample(m,3,1,depth,300)
        self.assertEqual(len(second.markers),1)
        self.assertTrue(second.markers[0].echo_confirmed)

    def test_far_echo_requires_one_more_lidar_observation(self):
        m = self.model()
        self.record_room(m,550,550)
        depth = np.full((8,8),550,dtype=np.int16)
        depth[2:6,2:6] = 300
        for i in range(3):
            _, scene = self.sample(m,3,i,depth,550)
            self.assertEqual(len(scene.markers),int(i==2))
        self.assertFalse(scene.markers[0].echo_confirmed)
