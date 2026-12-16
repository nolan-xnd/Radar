import unittest
from unittest.mock import Mock
from scanner_app.worker import ScannerThread
from scanner_app.protocol import BoardStatus, Mode, Health

class WatchdogTest(unittest.TestCase):
    def setUp(self):
        w = self.w = ScannerThread()
        w._link = Mock()
        w._port = 'mock'
        w._board = BoardStatus(1,0,Mode.IDLE,Health.READY,False,0)
        w._boot = 1
        w._last_message = 102.9
        w._command_at = 100

    def test_idle_without_ack(self):
        w = self.w
        w._center_pending = True
        w._watchdog(103.1)
        self.assertFalse(w._center_pending or w._centered)
        w._next_send = 104
        w._watchdog(103.2)
        self.assertEqual(w._next_send,104)

    def test_no_frames_despite_status(self):
        w = self.w
        w._running = w._centered = True
        w._watchdog(102.9)
        self.assertTrue(w._running)
        w._watchdog(103.1)
        self.assertFalse(w._running or w._centered)
        self.assertEqual(w._next_send,0)

    def test_fault_invalidates_center(self):
        w = self.w
        w._centered = True
        w._accept(BoardStatus(1,0,Mode.IDLE,Health.LIDAR_ERROR,False,255),103)
        self.assertFalse(w._centered)
