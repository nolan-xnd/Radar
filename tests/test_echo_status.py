from dataclasses import replace
import unittest
from scanner_app.model import ScannerModel
from scanner_app.protocol import SonarState
from test_radar_calibration import frame

class EchoStatus(unittest.TestCase):
    def test_echo_timeout_stale(self):
        m = ScannerModel()
        f = replace(frame(1,1,14),sonar_state=SonarState.ECHO,sonar_mm=312,sonar_us=1000)
        m.ingest(f,1.)
        self.assertIn("31.2 см",m.snapshot(1.).echo_status)
        self.assertEqual(len(m.snapshot(1.).sonar),1)
        m.ingest(f,2.2)
        self.assertIn("ожидание",m.snapshot(2.2).echo_status)
        m.ingest(replace(f,sonar_us=2000,sonar_state=SonarState.TIMEOUT,sonar_mm=0),2.3)
        self.assertIn("нет эха",m.snapshot(2.3).echo_status)
        self.assertEqual(len(m.snapshot(2.3).sonar),0)

    def test_counts_only_distinct_sensor_reports(self):
        m=ScannerModel()
        f=replace(frame(1,1,14),sonar_state=SonarState.ECHO,sonar_mm=312,sonar_us=1000)
        m.ingest(f,1.)
        m.ingest(f,1.1)
        self.assertIn("эхо: 1/1",m.snapshot(1.1).echo_status)
        m.ingest(replace(f,sonar_us=2000,sonar_state=SonarState.TIMEOUT),1.2)
        self.assertIn("эхо: 1/2",m.snapshot(1.2).echo_status)

    def test_electrical_diagnostic(self):
        from scanner_app.protocol import Flags
        for bits,label in [(Flags(0),"нет фронта"),(Flags.ECHO_RISE,"нет спада"),
                           (Flags.ECHO_HIGH,"высок"),(Flags.ECHO_RISE|Flags.ECHO_FALL,"вне диапазона")]:
            m=ScannerModel()
            f=frame(1,1,14)
            m.ingest(replace(f,sonar_state=SonarState.TIMEOUT,sonar_us=1000,
                             flags=f.flags|Flags.ECHO_DIAGNOSTICS|bits),1.)
            self.assertIn(label,m.snapshot(1.).echo_status)
