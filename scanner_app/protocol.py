from __future__ import annotations

import binascii
import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag

import numpy as np
import serial


class Mode(IntEnum):
    IDLE = 0
    RADAR = 1
    SCAN3D = 2


class SensorSource(IntEnum):
    HYBRID = 0
    LIDAR = 1
    SONAR = 2


class Health(IntEnum):
    STARTING = 0
    READY = 1
    LIDAR_ERROR = 2
    SERVO_ERROR = 3
    TASK_ERROR = 4


class SonarState(IntEnum):
    OFF = 0
    WAITING = 1
    TIMEOUT = 2
    ECHO = 3


class Flags(IntFlag):
    POSE_VALID = 1
    FULL_SWEEP = 2
    SONAR_SAME_SWEEP = 4
    STEP_RADAR = 8
    ECHO_RISE = 16
    ECHO_FALL = 32
    ECHO_HIGH = 64
    ECHO_DIAGNOSTICS = 128


@dataclass(frozen=True, slots=True)
class Frame:
    boot: int
    command: int
    sequence: int
    sweep: int
    time_us: int
    steps: int
    yaw: float
    pitch: float
    direction: int
    mode: Mode
    flags: Flags
    sonar_state: SonarState
    sonar_mm: int
    sonar_us: int
    sonar_yaw: float
    sonar_pitch: float
    depth_mm: np.ndarray
    target_status: np.ndarray

    @property
    def pose_valid(self) -> bool:
        return bool(self.flags & Flags.POSE_VALID)


@dataclass(frozen=True, slots=True)
class BoardStatus:
    boot: int
    command: int
    mode: Mode
    health: Health
    sonar_enabled: bool
    error: int
    source_control: bool = False
    active_source: SensorSource | None = None


RADAR_TILT_MIN = 130
RADAR_TILT_BASE = 160
RADAR_TILT_MAX = 170

YAW_MIN_DEG = 10
YAW_MAX_DEG = 40
YAW_DEFAULT_DEG = 40

VERSION = 1
FRAME = struct.Struct("<BBIIIIQhhhbBBBHQhh")
STATUS = struct.Struct("<BBIIBBBB")
CRC = struct.Struct("<H")
MAX_ENCODED = 256


def _decode_cobs(encoded: bytearray) -> bytes:
    decoded = bytearray()
    cursor = 0
    while cursor < len(encoded):
        code = encoded[cursor]
        stop = cursor + code
        if code == 0 or stop > len(encoded):
            raise ValueError("Incomplete COBS block")
        decoded.extend(encoded[cursor + 1:stop])
        if code != 255 and stop < len(encoded):
            decoded.append(0)
        cursor = stop
    return bytes(decoded)


def _decode_packet(encoded: bytearray) -> Frame | BoardStatus:
    raw = _decode_cobs(encoded)
    if len(raw) < 4 or raw[0] != VERSION:
        raise ValueError("Invalid protocol version or length")
    payload = raw[:-CRC.size]
    expected_crc = CRC.unpack_from(raw, len(payload))[0]
    if binascii.crc_hqx(payload, 0xFFFF) != expected_crc:
        raise ValueError("Bad packet checksum")
    if raw[1] == 2 and len(payload) == STATUS.size:
        _, _, boot, command, mode, health, sonar, error = STATUS.unpack(payload)
        source_code = (sonar >> 2) & 3
        return BoardStatus(boot, command, Mode(mode), Health(health), bool(sonar & 1), error,
                           bool(sonar & 2), SensorSource(source_code - 1) if sonar & 2 and source_code else None)
    if raw[1] == 1 and len(payload) == FRAME.size + 192:
        (_, _, boot, command, sequence, sweep, time_us, steps, yaw, pitch, direction,
         mode, flags, sonar_state, sonar_mm, sonar_us, sonar_yaw, sonar_pitch) = FRAME.unpack_from(payload)
        if direction not in (-1, 1) or mode not in (Mode.RADAR, Mode.SCAN3D):
            raise ValueError("Invalid direction or mode")
        depth = np.frombuffer(payload, "<i2", count=64, offset=FRAME.size).reshape(8, 8)
        statuses = np.frombuffer(payload, np.uint8, count=64, offset=FRAME.size + 128).reshape(8, 8)
        return Frame(boot, command, sequence, sweep, time_us, steps, yaw / 100, pitch / 100,
                     direction, Mode(mode), Flags(flags), SonarState(sonar_state), sonar_mm,
                     sonar_us, sonar_yaw / 100, sonar_pitch / 100, depth, statuses)
    raise ValueError("Unknown packet layout")


class FrameDecoder:
    def __init__(self) -> None:
        self._chunk = bytearray()
        self._overflow = False
        self.rejected = 0

    def feed(self, data: bytes) -> list[Frame | BoardStatus]:
        packets: list[Frame | BoardStatus] = []
        for byte in data:
            if byte == 0:
                if self._chunk and not self._overflow:
                    try:
                        packets.append(_decode_packet(self._chunk))
                    except ValueError:
                        self.rejected += 1
                self._overflow = False
                self._chunk.clear()
            elif not self._overflow:
                self._chunk.append(byte)
                if len(self._chunk) > MAX_ENCODED:
                    self._chunk.clear()
                    self._overflow = True
                    self.rejected += 1
        return packets


class SerialLink:
    def __init__(self, port: str) -> None:
        self._decoder = FrameDecoder()
        self._serial = serial.Serial(
            port=None, baudrate=115200, timeout=0.025, write_timeout=0.15,
            rtscts=False, dsrdtr=False, xonxoff=False,
        )
        self._serial.dtr = False
        self._serial.rts = False
        self._serial.port = port
        self._serial.open()

    def set_mode(self, mode: Mode, command: int, *, step_radar: bool = False, radar_tilt: int = RADAR_TILT_BASE, sector: int = YAW_DEFAULT_DEG, source: SensorSource = SensorSource.HYBRID) -> None:
        setting = f"RADAR:STEP {command}\n" if mode == Mode.RADAR and step_radar else ""
        if not RADAR_TILT_MIN <= radar_tilt <= RADAR_TILT_MAX:
            raise ValueError("Наклон вне допустимого диапазона")
        if not YAW_MIN_DEG <= sector <= YAW_MAX_DEG:
            raise ValueError("Горизонтальный сектор вне допустимого диапазона")
        suffix = ""
        if mode == Mode.RADAR:
            if radar_tilt != RADAR_TILT_BASE or sector != YAW_DEFAULT_DEG:
                suffix = f" {radar_tilt}"
            if sector != YAW_DEFAULT_DEG:
                suffix += f" {sector}"
        elif mode == Mode.SCAN3D and sector != YAW_DEFAULT_DEG:
            suffix = f" {sector}"
        prefix = "" if source == SensorSource.HYBRID or mode == Mode.IDLE else f"{SensorSource(source).name}:"
        self._serial.write(f"\n{setting}MODE:{prefix}{mode.name} {command}{suffix}\n".encode("ascii"))

    def set_center(self, command: int) -> None:
        self._serial.write(f"\nCENTER {command}\n".encode("ascii"))

    def pause(self) -> None:
        self._serial.write(b"\nSTOP\n")

    def read(self) -> list[Frame | BoardStatus]:
        size = min(self._serial.in_waiting, 4096)
        return self._decoder.feed(self._serial.read(size or 1))

    def close(self, *, stop_motion: bool) -> None:
        try:
            if stop_motion:
                self._serial.write(b"\nSTOP\n")
        except (serial.SerialException, OSError):
            pass
        finally:
            self._serial.close()

