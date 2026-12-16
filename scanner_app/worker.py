from __future__ import annotations

import queue
import secrets
import threading
import time
try:
    import winsound
except ImportError:
    winsound = None
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .model import ScannerModel
from .protocol import BoardStatus, Frame, Health, Mode, SensorSource, SerialLink, RADAR_TILT_BASE, RADAR_TILT_MIN, RADAR_TILT_MAX, YAW_MIN_DEG, YAW_MAX_DEG


class _Audio(threading.Thread):
    def __init__(self, report_error) -> None:
        super().__init__(name="radar audio", daemon=True)
        self._changed = threading.Condition()
        self._request: tuple[int, float] | None = None
        self._running = True
        self._report_error = report_error

    def update(self, request: tuple[int, float] | None) -> None:
        with self._changed:
            if request != self._request:
                self._request = request
                self._changed.notify()

    def stop(self) -> None:
        with self._changed:
            self._running = False
            self._changed.notify()
        self.join()

    def run(self) -> None:
        last_ping = 0.0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: not self._running or self._request is not None)
                if not self._running:
                    return
                tone, interval = self._request
                now = time.monotonic()
                wait = last_ping + interval - now
                if wait > 0:
                    self._changed.wait(wait)
                    continue
                last_ping = now
            try:
                if winsound is not None:
                    winsound.Beep(tone, 46)
            except RuntimeError as error:
                self._report_error(f"Звук недоступен · {error}")
                return


class ScannerThread(QThread):
    scene_ready = pyqtSignal(object)
    connection_state = pyqtSignal(str, str)
    operation = pyqtSignal(str)
    operation_error = pyqtSignal(str)
    alignment = pyqtSignal(float, float)
    motion_state = pyqtSignal(str)
    sonar_available = pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._commands: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._model = ScannerModel()
        self._audio = _Audio(self.operation_error.emit)
        self._sound = winsound is not None
        self._port: str | None = None
        self._link: SerialLink | None = None
        self._board: BoardStatus | None = None
        self._boot: int | None = None
        self._command_at = 0.0
        self._command = 0
        self._source = SensorSource.HYBRID
        self._radar_tilt = RADAR_TILT_BASE
        self._running = False
        self._centered = False
        self._center_pending = False
        self._motion_reported = None
        self._sequence: int | None = None
        self._last_message = 0.0
        self._last_frame = 0.0
        self._connected_at = 0.0
        self._next_open = 0.0
        self._next_send = 0.0
        self._reported: tuple[str, str] | None = None

    def submit(self, action: str, value: object = None) -> None:
        self._commands.put((action, value))

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        self._audio.start()
        next_scene = 0.0
        try:
            while not self._stop.is_set():
                self._handle_commands()
                now = time.monotonic()
                if self._port:
                    self._communicate(now)
                else:
                    self._report("idle", "Отключено")
                now = time.monotonic()
                self._sync_motion_state()
                if now >= next_scene:
                    self._publish(now)
                    next_scene = now + 0.05
                if self._link is None:
                    self._stop.wait(0.025)
        finally:
            self._close_link(stop_motion=True)
            self._audio.stop()

    def _handle_commands(self) -> None:
        for _ in range(24):
            try:
                action, value = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply(action, value)
            except (OSError, ValueError) as error:
                self.operation_error.emit(str(error))

    def _apply(self, action: str, value: object) -> None:
        if action == "connect":
            self._close_link(stop_motion=True)
            self._port = str(value)
            self._next_open = 0
        elif action == "disconnect":
            self._port = None
            self._close_link(stop_motion=True)
        elif action == "center":
            if (self._link is None or self._running or self._board is None
                    or self._board.mode != Mode.IDLE or self._board.health != Health.READY):
                raise ValueError("Сначала подключитесь и остановите сканирование")
            self._center_pending = True
            self._centered = False
            self._new_command()
        elif action == "start":
            if (not self._centered or self._center_pending or not self._link or self._running
                    or self._board is None or self._board.health != Health.READY
                    or self._board.mode != Mode.IDLE or time.monotonic() - self._last_message > 3.8):
                raise ValueError("Дождитесь готовности ESP32")
            if self._source != SensorSource.HYBRID and not self._board.source_control:
                raise ValueError("Для раздельной работы датчиков обновите прошивку ESP32.")
            self._running = True
            self._new_command()
        elif action == "pause":
            self._running = self._centered = self._center_pending = False
            self._model.lose_live_data()
            self._new_command()
            if self._link:
                self._link.pause()
        elif action == "sector":
            sector = int(value)
            if not YAW_MIN_DEG <= sector <= YAW_MAX_DEG or self._running:
                raise ValueError("Меняйте сектор в остановленном режиме")
            self._model.set_sector(sector)
        elif action == "mode":
            self._model.select_mode(Mode(value))
            if not self._center_pending:
                self._new_command()
        elif action == "range":
            was_step_radar = self._model.profile.step_radar
            self._model.set_range(int(value))
            if self._model.mode == Mode.RADAR and self._model.profile.step_radar != was_step_radar:
                self._model.remember_room()
                self._model.lose_live_data()
                if not self._center_pending:
                    self._new_command()
        elif action == "radar_tilt":
            tilt = int(value)
            if not RADAR_TILT_MIN <= tilt <= RADAR_TILT_MAX:
                raise ValueError("Наклон вне допустимого диапазона")
            if tilt != self._radar_tilt:
                self._radar_tilt = tilt
                if self._model.mode == Mode.RADAR:
                    self._model.reset_radar_background()
                    if not self._center_pending:
                        self._new_command()
        elif action == "source":
            source = SensorSource(value)
            if source != self._source:
                if self._running and self._board and not self._board.source_control and source != SensorSource.HYBRID:
                    self._running = False
                    self._centered = False
                    if self._link:
                        self._link.pause()
                    self.operation_error.emit("Для раздельной работы датчиков обновите прошивку ESP32.")
                self._source = source
                self._model.set_source(source)
                self._new_command()
        elif action == "hybrid":
            self._model.hybrid = bool(value)
            self._model.tracker.silence()
        elif action == "remember":
            if not self._running:
                raise ValueError("Сначала запустите сканирование")
            self._model.remember_room()
            self.operation.emit("Запись фона: оставьте сектор неподвижным.")
        elif action == "clear":
            self._model.clear_3d()
        elif action == "sound":
            self._sound = bool(value) and winsound is not None
            if not self._sound:
                self._audio.update(None)
        elif action == "level":
            self._model.set_level(*value)
        elif action == "auto_level":
            angles = self._model.align_table()
            self._model.set_level(*angles)
            self.alignment.emit(*angles)
            self.operation.emit("Карта выровнена по столу")
        elif action == "export":
            path = Path(value)
            count = self._model.export(path)
            self.operation.emit(f"Сохранено {count} точек · {path.name}")

    def _new_command(self) -> None:
        self._command_at = time.monotonic()
        self._command = secrets.randbelow(0xFFFFFFFF) + 1
        self._sequence = None
        self._last_frame = 0
        self._next_send = 0

    def _communicate(self, now: float) -> None:
        try:
            if self._link is None:
                if now < self._next_open:
                    return
                self._link = SerialLink(self._port)
                self._connected_at = now
                self._new_command()
            self._watchdog(now)
            if now >= self._next_send:
                if self._running:
                    self._link.set_mode(self._model.mode, self._command,
                                        step_radar=(self._model.profile.step_radar or self._model.sector <= 20),
                                        radar_tilt=self._radar_tilt, sector=self._model.sector, source=self._source)
                elif self._center_pending:
                    self._link.set_center(self._command)
                else:
                    self._link.pause()
                self._next_send = now + 0.72
            for packet in self._link.read():
                self._accept(packet, time.monotonic())
            self._show_connection(time.monotonic())
        except OSError as error:
            self._close_link(stop_motion=False)
            self._next_open = time.monotonic() + 1.3
            code = getattr(error, "winerror", None)
            if code == 5 or "PermissionError(13" in str(error):
                self._report("error", f"{self._port} занят · закройте монитор порта")
            else:
                self._report("error", f"{self._port} недоступен · подключение повторится")

    def _close_link(self, *, stop_motion: bool) -> None:
        link, self._link = self._link, None
        if link is not None:
            try:
                link.close(stop_motion=stop_motion)
            except OSError:
                pass
            self._model.lose_live_data()
        self._board = None
        self.sonar_available.emit(False)
        self._last_message = 0
        self._running = self._centered = self._center_pending = False
        self._audio.update(None)

    def _accept(self, packet: Frame | BoardStatus, now: float) -> None:
        if isinstance(packet, Frame) and packet.command != self._command:
            return
        self._last_message = now
        if packet.boot != self._boot:
            self._boot = packet.boot
            self._board = None
            self._model.new_session()
            self._sequence = None
            self._running = self._centered = self._center_pending = False
            self._next_send = 0
        if isinstance(packet, BoardStatus):
            if (packet.health != Health.READY
                    and (self._board is None or self._board.health == Health.READY)):
                self._model.lose_live_data()
                self._last_frame = 0
            if self._board is None or self._board.sonar_enabled != packet.sonar_enabled:
                self.sonar_available.emit(packet.sonar_enabled)
            self._board = packet
            if (self._running or self._centered or self._center_pending) and packet.health != Health.READY:
                self._running = self._centered = self._center_pending = False
                self._next_send = 0
            # The board keeps its step counter across STOP. Do not redefine
            # zero at the last scan position on reconnect or resume.
            if (not self._running and not self._center_pending and packet.mode == Mode.IDLE
                    and packet.health == Health.READY and packet.command == 0):
                self._centered = True
            if (self._center_pending and packet.mode == Mode.IDLE
                    and packet.command == self._command and packet.health == Health.READY):
                self._center_pending = False
                self._model.reset_radar_background()
                self._model.clear_3d()
                self._centered = True
                self.operation.emit("Центр принят ESP32. Можно начать сканирование.")
        elif self._running and packet.mode == self._model.mode:
            if self._sequence is not None:
                advance = (packet.sequence - self._sequence) & 0xFFFFFFFF
                if advance == 0 or advance > 0x7FFFFFFF:
                    return
            self._sequence = packet.sequence
            self._last_frame = now
            self._model.ingest(packet, now)

    def _watchdog(self, now: float) -> None:
        reason = None
        if self._center_pending and now - self._command_at >= 3.0:
            reason = "Нет подтверждения центра. Проверьте прошивку и повторите."
        elif self._running and now - max(self._last_frame, self._command_at) >= 3.0:
            reason = "Нет кадров выбранного датчика. Проверьте прошивку. Сканирование остановлено."
        elif (self._running or self._centered or self._center_pending) and now - self._last_message > 3.8:
            reason = "Потеря связи. После восстановления нажмите «Пуск»."
        if reason:
            self._running = self._centered = self._center_pending = False
            self._model.lose_live_data()
            self._new_command()
            self.operation_error.emit(reason)

    def _show_connection(self, now: float) -> None:
        if now - max(self._connected_at, self._last_message) > 3.8:
            self._report("error", f"{self._port} · нет ответа ESP32")
            return
        board = self._board
        if board is None or board.health == Health.STARTING:
            self._report("waiting", f"{self._port} · ожидание ESP32")
        elif board.health == Health.LIDAR_ERROR:
            self._report("error", f"Сбой лидара · код {board.error} · переподключение I²C")
        elif board.health == Health.SERVO_ERROR:
            self._report("error", "Ошибка настройки ШИМ сервы")
        elif board.health == Health.TASK_ERROR:
            self._report("error", "ESP32 не смог запустить задачу")
        elif not self._running:
            status = ("установка центра" if self._center_pending else
                      "готово к запуску" if self._centered else
                      "ожидание готовности" if board.mode == Mode.IDLE else
                      "остановка приводов")
            self._report("ready" if self._centered or board.mode == Mode.IDLE else "waiting",
                         f"{self._port} · {status}")
        elif board.command != self._command or board.mode != self._model.mode:
            self._report("waiting", f"{self._port} · переключение режима")
        elif not self._last_frame or now - self._last_frame > 0.9:
            self._report("waiting", f"{self._port} · ожидание кадров")
        else:
            sonar = "" if board.sonar_enabled else " · сонар отключён в прошивке"
            self._report("ready", f"{self._port} · связь установлена{sonar}")

    def _sync_motion_state(self) -> None:
        board = self._board
        if self._port is None:
            state = "disconnected"
        elif self._running:
            state = "running"
        elif (board is None or board.health != Health.READY or board.mode != Mode.IDLE
              or time.monotonic() - self._last_message > 3.8):
            state = "waiting"
        elif self._center_pending:
            state = "centering"
        elif self._centered:
            state = "ready"
        else:
            state = "waiting"
        if state != self._motion_reported:
            self._motion_reported = state
            self.motion_state.emit(state)

    def _report(self, state: str, text: str) -> None:
        if self._reported != (state, text):
            self._reported = (state, text)
            self.connection_state.emit(state, text)

    def _publish(self, now: float) -> None:
        scene = self._model.snapshot(now)
        if self._sound and scene.mode == Mode.RADAR and scene.ping_distance is not None:
            self._audio.update(scene.range.ping(scene.ping_distance))
        else:
            self._audio.update(None)
        self.scene_ready.emit(scene)

