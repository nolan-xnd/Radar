import unittest
import numpy as np
from scanner_app.detection import Tracker, Detection
from scanner_app.geometry import RangeProfile
from test_objects import scene

class SurfaceTest(unittest.TestCase):
    def test_book_reverse_and_removal(self):
        tracker=Tracker()
        prof=RangeProfile.for_cm(60)
        scan=scene()
        t=0
        def step(sweep, x=None):
            nonlocal t
            t+=.25
            ds=[]
            if x is not None:
                pts=np.array([(u,.30,.07) for u in np.linspace(max(-.10,x-.06),min(.10,x+.06),7)])
                ds=[Detection(pts.mean(axis=0),True,True,float(np.ptp(pts[:,0])),points=pts)]
            tracker.update(ds,scan,prof,t,near_radar=True,sweep=sweep)
            return [m for m in tracker.markers(t,near_radar=True) if m.visible]
        for x in np.linspace(-.11,.11,15):
            step(1,x)
        m=step(2,.11)
        self.assertEqual(len(m),1)
        self.assertTrue(m[0].locked)
        self.assertAlmostEqual(m[0].width_m,.20,delta=.025)
        for x in np.linspace(.10,-.11,15):
            now=step(2,x)
            self.assertEqual(len(now),1)
            self.assertEqual(m[0].track_id, now[0].track_id)
            np.testing.assert_array_equal(m[0].contour,now[0].contour)
            self.assertEqual(m[0].width_m,now[0].width_m)
        for sweep in (3,4,5):
            out=step(sweep)
        self.assertFalse(out)

    def test_fixed_contour_removed_by_repeated_free_ray(self):
        tracker=Tracker()
        prof=RangeProfile.for_cm(150)
        scan=scene()
        pts=np.array([(u,.30,.0675) for u in np.linspace(-.04,.04,9)])
        target=Detection(pts.mean(axis=0),True,True,.08,points=pts)
        for i in range(4):
            tracker.update([target],scan,prof,i*.15,sweep=1)
        tracker.update([target],scan,prof,.7,sweep=2)
        self.assertTrue(tracker.markers(.7)[0].locked)
        for i in range(4):
            tracker.update([],scene(.75),prof,.9+i*.15,sweep=2)
        self.assertFalse(any(m.visible for m in tracker.markers(1.5)))
