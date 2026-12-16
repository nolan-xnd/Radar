"""Explicit, short hardware check. Does not flash or change calibration."""
from __future__ import annotations

import collections
import glob
import random
import statistics
import subprocess
import time

import numpy as np
from .protocol import BoardStatus, Flags, Frame, Health, Mode, SensorSource, SerialLink, SonarState


def run() -> int:
    ports = glob.glob("/dev/cu.usbmodem*")
    if len(ports) != 1:
        print("Нужен один ESP32 на USB. Найдено:", ports)
        return 1
    port = ports[0]
    occupied = subprocess.run(["/usr/sbin/lsof", port], capture_output=True, text=True)
    if occupied.returncode == 0:
        print("USB занят. Полностью закройте «Сканер пространства» и Arduino Serial Monitor.")
        return 1
    isolated = input("Только сонар, без лазера? [да/нет] ").strip().lower() in ("да", "д", "yes", "y")
    print("Тест ±10°, наклон 160°, 15 секунд. Прошивка и калибровка не меняются.")
    if input("5 В, согласование ECHO до 3,3 В, свободные провода и предмет в 30–50 см проверены? [да/нет] ").strip().lower() not in ("да", "д", "yes", "y"):
        print("Тест отменён.")
        return 1
    try:
        link = SerialLink(port)
    except OSError as exc:
        print("Не удалось открыть USB:", exc)
        return 1
    try:
        link.pause()
        deadline = time.monotonic() + 6
        status = None
        while time.monotonic() < deadline:
            for packet in link.read():
                if isinstance(packet, BoardStatus):
                    status = packet
            if status and status.health == Health.READY and status.mode == Mode.IDLE:
                break
        if not status or status.health != Health.READY or status.mode != Mode.IDLE:
            print("ESP32 не готов:", status)
            return 1
        print("ESP32 готов; сонар разрешён прошивкой:", status.sonar_enabled)
        if isolated and not status.source_control:
            print("Установите новую прошивку с раздельными режимами.")
            return 1
        command = random.randrange(1, 2**31)
        end = time.monotonic() + 15
        next_send = 0.0
        frames = []
        echoes = {}
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= next_send:
                link.set_mode(Mode.RADAR, command, step_radar=True, radar_tilt=160, sector=10, source=SensorSource.SONAR if isolated else SensorSource.HYBRID)
                next_send = now + .65
            for packet in link.read():
                if isinstance(packet, Frame) and packet.command == command:
                    frames.append(packet)
                    if packet.sonar_us:
                        echoes[packet.sonar_us] = packet
        distances = []
        for frame in frames:
            valid = (frame.target_status == 5) & (frame.depth_mm > 0)
            if np.any(valid):
                distances.append(int(np.min(frame.depth_mm[valid])))
        hits = [frame.sonar_mm for frame in echoes.values() if frame.sonar_state == SonarState.ECHO]
        diag = [frame for frame in echoes.values() if frame.flags & Flags.ECHO_DIAGNOSTICS]
        print("\nРЕЗУЛЬТАТ")
        print("Кадров ESP32:", len(frames))
        print("Лидар: кадров с действительной зоной:", len(distances))
        if distances:
            print(f"Лидар: медиана ближайших зон {statistics.median(distances)/10:.1f} см")
        print(f"Сонар: успешных эхо {len(hits)}/{len(echoes)}")
        print("Эхо по состояниям:", dict(collections.Counter(p.sonar_state.name for p in echoes.values())))
        if hits:
            print(f"Сонар: медиана {statistics.median(hits)/10:.1f} см, диапазон {min(hits)/10:.1f}–{max(hits)/10:.1f} см")
        if diag:
            for label, flag in (("Фронт ECHO",Flags.ECHO_RISE),("Спад ECHO",Flags.ECHO_FALL),("ECHO высок до TRIG",Flags.ECHO_HIGH)):
                print(f"{label}: {sum(bool(p.flags & flag) for p in diag)}/{len(diag)}")
        else:
            print("Диагностических флагов ECHO нет.")
        if frames:
            print(f"Радар: зарегистрированные углы {min(p.yaw for p in frames):.1f}…{max(p.yaw for p in frames):.1f}°")
        print("Пакетов с ошибкой декодирования:", link._decoder.rejected)
        if isolated and distances:
            print("ОШИБКА: лидар передаёт зоны в режиме сонар.")
            return 2
        if not hits:
            print("Сонар НЕ подтверждён: нет успешных эхо.")
        elif isolated:
            print("Сонар передал реальные данные; лидар намеренно выключен.")
        elif not distances:
            print("Лидар НЕ подтверждён.")
        else:
            print("Оба датчика передали реальные данные. Точность и совпадение целей требуют отдельной проверки.")
        return 0 if hits and (distances or isolated) else 2
    finally:
        try:
            link.pause()
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                if any(isinstance(p, BoardStatus) and p.mode == Mode.IDLE for p in link.read()):
                    print("Остановка подтверждена.")
                    break
            else:
                print("Нет подтверждения остановки; сработает тайм-аут связи.")
        finally:
            link.close(stop_motion=True)


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        print("Диагностика прервана.")
        raise SystemExit(130)
