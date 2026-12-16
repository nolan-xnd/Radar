from __future__ import annotations

import sys
import argparse
import platform
from pathlib import Path

import pyqtgraph as pg
from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QFont, QShortcut, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog,
    QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget, QScrollArea,
)
from serial.tools import list_ports

from .model import Scene
from .protocol import SensorSource, Mode, RADAR_TILT_BASE, RADAR_TILT_MIN, RADAR_TILT_MAX, YAW_MIN_DEG, YAW_MAX_DEG, YAW_DEFAULT_DEG
from .views import (
    ABSORBER_COLOR, LIDAR_COLOR, SONAR_COLOR, TARGET_COLOR,
    RadarView, RoomView, Source,
)
from .worker import ScannerThread

STYLE = """
QWidget { color: #dbece5; background-color: #0b1716; }
QMainWindow, QFrame#panel { background-color: #0b1716; }
QFrame#toolbar { background-color: #112622; border-radius: 9px; }
QFrame#viewport { border: 1px solid #28453c; }
QLabel, QWidget#group, QScrollArea { background: transparent; }
QLabel#metric { font-size: 15px; font-weight: 600; color: #b7f5de; }
QLabel#groupTitle { font-size: 14px; font-weight: 600; color: #f0fff9; }
QPushButton#stop:enabled { color: #ffcabf; background: #522b26; border-color: #bf7566; font-weight: bold; }
QPushButton#stop:hover:enabled { background: #74352d; }
QPushButton:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #98e3cf; }
QSpinBox:disabled, QDoubleSpinBox:disabled { color: #75928a; }
QPushButton#mode:checked { background: #285d50; color: #defff5; border-color: #5ba08c; }
QLabel#hint { color: #c1e6d9; }
QFrame#viewport { border-radius: 6px; }
QLabel#title { font-weight: 650; font-size: 20px; color: #effaf4; }
QLabel#secondary { color: #a0bcb2; }
QLabel#connection { color: #afc8bf; }
QLabel#connection[state="ready"] { color: #84eac2; }
QLabel#connection[state="error"] { color: #ffad9b; }
QLabel#connection[state="waiting"] { color: #eed094; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #17312b; border: 1px solid #30534a; border-radius: 6px;
    padding: 4px 8px; min-height: 22px;
}
QPushButton:hover, QComboBox:hover { background-color: #20473b; border-color: #56947e; }
QPushButton:pressed { background-color: #264f43; }
QPushButton:checked { background-color: #225242; border-color: #58b498; color: #e6fff6; }
QPushButton#accent { background-color: #8ceacb; color: #102922; border-color: #8ceacb; font-weight: 650; }
QPushButton#accent:hover { background-color: #a7f4dc; }
QPushButton#accent:disabled, QPushButton:disabled, QComboBox:disabled {
    color: #849d94; background-color: #172724; border-color: #30433e;
}
QComboBox QAbstractItemView {
    background-color: #17312b; selection-background-color: #225242; border: 1px solid #56947e;
}
QToolTip { background-color: #16332b; border: 1px solid #56947e; color: #effaf4; }
"""


def _button(label: str, *, accent: bool = False, checkable: bool = False) -> QPushButton:
    button = QPushButton(label)
    button.setCheckable(checkable)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if accent:
        button.setObjectName("accent")
    return button


def _toolbar() -> tuple[QFrame, QHBoxLayout]:
    frame = QFrame()
    frame.setObjectName("toolbar")
    row = QHBoxLayout(frame)
    row.setContentsMargins(10, 7, 10, 7)
    row.setSpacing(7)
    return frame, row


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Сканер пространства")
        self.resize(1350, 890)
        self.setMinimumSize(970, 595)
        self.setStyleSheet(STYLE)
        self.mode = Mode.RADAR
        self.source = Source.HYBRID
        self.has_sonar = False
        self._ranges = {Mode.RADAR: 60, Mode.SCAN3D: 400}
        self._connected_requested = False
        self._last_notice = ""

        self.worker = ScannerThread()
        self.worker.scene_ready.connect(self._show_scene)
        self.worker.connection_state.connect(self._show_state)
        self.worker.operation.connect(self._show_notice)
        self.worker.operation_error.connect(self._show_error)
        self.worker.alignment.connect(self._show_alignment)
        self.worker.motion_state.connect(self._show_motion_state)
        self.worker.sonar_available.connect(self._sonar_changed)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(17, 13, 17, 10)
        outer.setSpacing(8)
        self.setCentralWidget(root)
        outer.addLayout(self._header())
        content = QHBoxLayout()
        content.setSpacing(12)
        outer.addLayout(content, 1)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(302)
        panel = QWidget()
        sidebar = QVBoxLayout(panel)
        sidebar.setContentsMargins(0, 0, 4, 0)
        sidebar.setSpacing(8)
        sidebar.addWidget(self._motion_controls())
        sidebar.addWidget(self._controls())
        sidebar.addWidget(self._background_controls())
        scroll.setWidget(panel)
        content.addWidget(scroll)
        canvas = QVBoxLayout()
        canvas.setSpacing(8)
        content.addLayout(canvas, 1)

        self.action_stack = QStackedWidget()
        self.action_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.action_stack.addWidget(self._radar_controls())
        self.action_stack.addWidget(self._room_controls())
        sidebar.addWidget(self.action_stack)
        sidebar.addStretch()
        self.live = QLabel("Нет данных")
        self.live.setObjectName("metric")
        self.live.setWordWrap(True)
        self.live.setFixedHeight(38)
        canvas.addWidget(self.live)
        self.stop_key = QShortcut(QKeySequence("Esc"), self)
        self.stop_key.activated.connect(self.pause_button.click)

        self.radar = RadarView()
        self.room = RoomView()
        self.radar.set_source(self.source)
        self.room.set_source(self.source)
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.radar)
        self.view_stack.addWidget(self.room)
        viewport = QFrame()
        viewport.setObjectName("viewport")
        inner = QVBoxLayout(viewport)
        inner.setContentsMargins(1, 1, 1, 1)
        inner.addWidget(self.view_stack)
        canvas.addWidget(viewport, 1)
        outer.addLayout(self._footer())
        self.refresh_ports()
        self._update_presets()
        self._update_legend()
        self._show_motion_state("disconnected")
        self.worker.submit("range", self._ranges[Mode.RADAR])
        self.worker.start()

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        title = QLabel("Сканер пространства")
        title.setObjectName("title")
        row.addWidget(title)
        row.addSpacing(12)

        self.modes = modes = QButtonGroup(self)
        for mode, title in ((Mode.RADAR, "Радар"), (Mode.SCAN3D, "3D-карта")):
            tab = _button(title, checkable=True)
            tab.setObjectName("mode")
            tab.setMinimumWidth(74)
            tab.setChecked(mode == self.mode)
            modes.addButton(tab, int(mode))
            tab.toggled.connect(lambda checked, value=mode: self._select_mode(value) if checked else None)
            row.addWidget(tab)
        row.addStretch(1)
        self.port_box = QComboBox()
        self.port_box.setAccessibleName("Последовательный порт")
        self.port_box.setMinimumWidth(180)
        self.port_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.port_box.currentIndexChanged.connect(self._enable_connect)
        row.addWidget(self.port_box)
        self.refresh = _button("Обновить")
        self.refresh.setToolTip("Обновить список USB-портов")
        self.refresh.clicked.connect(self.refresh_ports)
        row.addWidget(self.refresh)
        self.connect_button = _button("Подключить", accent=True)
        self.connect_button.clicked.connect(self._connect_clicked)
        row.addWidget(self.connect_button)
        self.fullscreen = _button("Развернуть")
        self.fullscreen.setToolTip("Полноэкранный режим")
        self.fullscreen.clicked.connect(self._toggle_fullscreen)
        row.addWidget(self.fullscreen)
        return row

    @staticmethod
    def _group(title: str):
        panel = QFrame()
        panel.setObjectName("toolbar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(7)
        label = QLabel(title)
        label.setObjectName("groupTitle")
        layout.addWidget(label)
        return panel, layout

    @staticmethod
    def _hint(text="", lines=3):
        label = QLabel(text)
        label.setObjectName("hint")
        label.setWordWrap(True)
        label.setMinimumWidth(140)
        label.setFixedHeight(lines * label.fontMetrics().lineSpacing() + 4)
        label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        return label

    def _controls(self) -> QFrame:
        frame, col = self._group("Измерение")
        row = QHBoxLayout()
        col.addLayout(row)
        row.addWidget(QLabel("Дальность"), 1)
        self.range_box = QSpinBox()
        self.range_box.setAccessibleName("Рабочая дальность")
        self.range_box.setRange(30, 400)
        self.range_box.setSuffix(" см")
        self.range_box.setKeyboardTracking(False)
        self.range_box.setMinimumWidth(99)
        self.range_box.setValue(self._ranges[self.mode])
        self.range_box.valueChanged.connect(self._set_range)
        row.addWidget(self.range_box)
        choices = QHBoxLayout()
        choices.setSpacing(4)
        col.addLayout(choices)
        self.presets = {}
        for cm in (30, 60, 150, 300, 400):
            preset = _button(str(cm), checkable=True)
            preset.setStyleSheet("padding: 2px 3px;")
            preset.setToolTip(f"Дальность {cm} см")
            preset.clicked.connect(lambda checked, value=cm: self._preset_clicked(value))
            self.presets[cm] = preset
            choices.addWidget(preset, 1)
        self.radar_tilt_controls = QWidget()
        self.radar_tilt_controls.setObjectName("group")
        tilt_row = QHBoxLayout(self.radar_tilt_controls)
        tilt_row.setContentsMargins(0, 0, 0, 0)
        tilt_row.addWidget(QLabel("Наклон"), 1)
        self.radar_tilt = QSpinBox()
        self.radar_tilt.setAccessibleName("Физический наклон головки")
        self.radar_tilt.setRange(RADAR_TILT_MIN, RADAR_TILT_MAX)
        self.radar_tilt.setValue(RADAR_TILT_BASE)
        self.radar_tilt.setSuffix("°")
        self.radar_tilt.setKeyboardTracking(False)
        self.radar_tilt.setMinimumWidth(76)
        self.radar_tilt.setToolTip(f"Введите угол и нажмите Enter. {RADAR_TILT_BASE}° — примерный горизонт. Смена угла обновит фон.")
        self.radar_tilt.valueChanged.connect(lambda angle: self.worker.submit("radar_tilt", angle))
        tilt_row.addWidget(self.radar_tilt)
        neutral = _button("Прямо")
        neutral.clicked.connect(lambda: self.radar_tilt.setValue(RADAR_TILT_BASE))
        tilt_row.addWidget(neutral)
        col.addWidget(self.radar_tilt_controls)
        source_row = QHBoxLayout()
        col.addLayout(source_row)
        self.sources = QButtonGroup(self)
        self.source_buttons = {}
        for source in (Source.LIDAR, Source.HYBRID, Source.SONAR):
            button = _button(source.value, checkable=True)
            button.setStyleSheet("padding: 3px 4px;")
            self.sources.addButton(button)
            self.source_buttons[source] = button
            button.setChecked(source == self.source)
            button.setEnabled(source != Source.SONAR)
            button.toggled.connect(lambda checked, src=source: self._select_source(src) if checked else None)
            source_row.addWidget(button, 1)
        self.source_hint = self._hint("Сонар не подключён")
        col.addWidget(self.source_hint)
        self.sound = _button("Звук вкл", checkable=True)
        self.sound.setChecked(platform.system() == "Windows")
        self.sound.toggled.connect(self._set_sound)
        if platform.system() == "Windows":
            col.addWidget(self.sound)
        return frame

    def _motion_controls(self) -> QFrame:
        frame, col = self._group("Сканирование")
        row = QHBoxLayout()
        col.addLayout(row)
        row.addWidget(QLabel("От центра"), 1)
        self.sector_box = QSpinBox()
        self.sector_box.setAccessibleName("Горизонтальный полусектор")
        self.sector_box.setRange(YAW_MIN_DEG, YAW_MAX_DEG)
        self.sector_box.setSingleStep(5)
        self.sector_box.setValue(YAW_DEFAULT_DEG)
        self.sector_box.setPrefix("±")
        self.sector_box.setSuffix("°")
        self.sector_box.setMinimumWidth(99)
        self.sector_box.setToolTip("Угол в каждую сторону от центра. Меняется только при остановке.")
        self.sector_box.setKeyboardTracking(False)
        self.sector_box.valueChanged.connect(lambda deg: self.worker.submit("sector", deg))
        row.addWidget(self.sector_box)
        self.center_button = _button("Изменить центр вручную")
        self.center_button.setToolTip("Установить текущее направление как 0°. Фон и карта сбросятся.")
        self.center_button.clicked.connect(lambda: self.worker.submit("center"))
        run = QHBoxLayout()
        col.addLayout(run)
        self.start_button = _button("Пуск", accent=True)
        self.start_button.clicked.connect(lambda: self.worker.submit("start"))
        run.addWidget(self.start_button, 1)
        self.pause_button = _button("Стоп  ·  Esc")
        self.pause_button.setObjectName("stop")
        self.pause_button.clicked.connect(lambda: self.worker.submit("pause"))
        run.addWidget(self.pause_button, 1)
        self.motion_hint = self._hint()
        col.addWidget(self.motion_hint)
        col.addWidget(self.center_button)
        return frame

    def _show_motion_state(self, state: str) -> None:
        self._motion_state = state
        self.center_button.setEnabled(state == "ready")
        self.start_button.setEnabled(state == "ready")
        self.pause_button.setEnabled(state == "running")
        self.sector_box.setEnabled(state not in ("running", "centering"))
        self.remember.setEnabled(state == "running")
        self.motion_hint.setText({
            "disconnected": "Выберите порт ESP32 и нажмите «Подключить».",
            "waiting": "Ожидаем ответа контроллера…",
            "centering": "Контроллер подтверждает центр…",
            "ready": "Готово. Освободите сектор и нажмите «Пуск».",
            "running": "Идёт сканирование. Для смены сектора нажмите «Стоп».",
        }.get(state, "Проверьте соединение с ESP32."))

    def _background_controls(self) -> QFrame:
        frame, col = self._group("Фон помещения")
        self.remember = _button("Запомнить комнату")
        self.remember.setToolTip("Уберите демонстрационные предметы и дождитесь завершения калибровки.")
        self.remember.clicked.connect(lambda: self.worker.submit("remember"))
        col.addWidget(self.remember)
        self.background_info = self._hint("Перед запоминанием освободите сектор.", lines=3)
        col.addWidget(self.background_info)
        return frame

    def _radar_controls(self) -> QFrame:
        frame, col = self._group("Данные датчика")
        self.raw_info = self._hint("Ожидание данных")
        col.addWidget(self.raw_info)
        return frame

    def _room_controls(self) -> QFrame:
        frame, col = self._group("Выравнивание карты")
        row = QHBoxLayout()
        col.addLayout(row)
        left, right = QVBoxLayout(), QVBoxLayout()
        row.addLayout(left, 1)
        row.addLayout(right, 1)
        self.pitch = self._angle_input("Наклон", left)
        self.roll = self._angle_input("Крен", right)
        self.pitch.valueChanged.connect(self._level_changed)
        self.roll.valueChanged.connect(self._level_changed)
        row = QHBoxLayout()
        col.addLayout(row)
        align = _button("По столу")
        align.setToolTip("Рассчитать поправку по видимой поверхности стола")
        align.clicked.connect(lambda: self.worker.submit("auto_level"))
        row.addWidget(align)
        clear = _button("Очистить 3D")
        clear.clicked.connect(lambda: self.worker.submit("clear"))
        row.addWidget(clear)
        self.room_info = self._hint()
        self.room_info.setToolTip("Двойной щелчок по 3D-карте возвращает исходный вид.")
        col.addWidget(self.room_info)
        self.save = _button("Сохранить .PLY", accent=True)
        self.save.setEnabled(False)
        self.save.setToolTip("Доступно после повторного наблюдения поверхности")
        self.save.clicked.connect(self._export_clicked)
        col.addWidget(self.save)
        return frame

    @staticmethod
    def _angle_input(title: str, row: QVBoxLayout) -> QDoubleSpinBox:
        row.addWidget(QLabel(title))
        field = QDoubleSpinBox()
        field.setAccessibleName(title)
        field.setRange(-15, 15)
        field.setDecimals(2)
        field.setSingleStep(0.25)
        field.setSuffix("°")
        field.setKeyboardTracking(False)
        row.addWidget(field)
        return field

    def _footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self.connection = QLabel("Отключено")
        self.connection.setObjectName("connection")
        row.addWidget(self.connection)
        self.notice = QLabel()
        self.notice.setObjectName("secondary")
        self.notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.notice.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.notice, 1)
        self.legend = QLabel()
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.legend)
        return row

    def refresh_ports(self) -> None:
        ports = sorted(list_ports.comports(), key=lambda port: (
            port.vid != 0x303A, port.vid is None, port.device))
        selected = self.port_box.currentData()
        self.port_box.blockSignals(True)
        self.port_box.clear()
        for port in ports:
            label = port.device.removeprefix("/dev/cu.")
            self.port_box.addItem(f"ESP32 · {label}" if port.vid == 0x303A else label, port.device)
            self.port_box.setItemData(self.port_box.count() - 1, port.description, Qt.ItemDataRole.ToolTipRole)
        if selected:
            index = self.port_box.findData(selected)
            if index >= 0:
                self.port_box.setCurrentIndex(index)
        if not ports:
            self.port_box.addItem("Нет USB-портов")
        elif not selected and not any(port.vid == 0x303A for port in ports):
            self.port_box.setPlaceholderText("Выберите USB-порт")
            self.port_box.setCurrentIndex(-1)
        self.port_box.blockSignals(False)
        self._enable_connect()

    def _enable_connect(self) -> None:
        self.connect_button.setEnabled(self._connected_requested or bool(self.port_box.currentData()))

    def _connect_clicked(self) -> None:
        if self._connected_requested:
            self._connected_requested = False
            self._show_motion_state("disconnected")
            self.worker.submit("disconnect")
        else:
            port = self.port_box.currentData()
            if not port:
                return
            self._connected_requested = True
            self._show_motion_state("waiting")
            self.worker.submit("connect", port)
            self._show_state("waiting", f"{port} · открытие порта")
        self.connect_button.setText("Отключить" if self._connected_requested else "Подключить")
        self.port_box.setEnabled(not self._connected_requested)
        self.refresh.setEnabled(not self._connected_requested)
        self._enable_connect()

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showMaximized()
            self.fullscreen.setText("Развернуть")
        else:
            self.showFullScreen()
            self.fullscreen.setText("В окно")

    def _show_state(self, state: str, text: str) -> None:
        self.connection.setProperty("state", state)
        self.connection.setToolTip(text)
        self.connection.setText(text.replace(" · сонар отключён в прошивке", ""))
        self.connection.style().unpolish(self.connection)
        self.connection.style().polish(self.connection)

    def _select_mode(self, mode: Mode) -> None:
        if self.mode == mode:
            return
        self.mode = mode
        self._update_legend()
        self.radar_tilt_controls.setVisible(mode == Mode.RADAR)
        index = 0 if mode == Mode.RADAR else 1
        self.action_stack.setCurrentIndex(index)
        self.view_stack.setCurrentIndex(index)
        with QSignalBlocker(self.range_box):
            self.range_box.setValue(self._ranges[mode])
        self._update_presets()
        self.worker.submit("mode", mode)

    def _set_range(self, cm: int) -> None:
        self._ranges[self.mode] = cm
        self._update_presets()
        self.worker.submit("range", cm)

    def _update_presets(self) -> None:
        for cm, button in self.presets.items():
            button.setChecked(cm == self._ranges[self.mode])

    def _preset_clicked(self, cm: int) -> None:
        if self.range_box.value() == cm:
            self._update_presets()
        else:
            self.range_box.setValue(cm)

    def _sonar_changed(self, enabled):
        self.has_sonar = enabled
        self.source_buttons[Source.SONAR].setEnabled(enabled)
        if not enabled and self.source == Source.SONAR:
            self.source_buttons[Source.LIDAR].setChecked(True)
        self._update_legend()

    def _select_source(self, source: Source) -> None:
        self.source = source
        self.worker.submit("source", SensorSource[source.name])
        self.radar.set_source(source)
        self.room.set_source(source)
        self._update_legend()

    def _update_legend(self) -> None:
        self.source_hint.setText("Лидар и сонар доступны" if self.has_sonar else
                                 "Гибрид: только лидар · сонар выключен" if self.source == Source.HYBRID else
                                 "Сонар выключен или недоступен")
        entries = []
        if self.source != Source.SONAR:
            entries.append((LIDAR_COLOR, "Лидар"))
        if self.has_sonar and self.source != Source.LIDAR:
            entries.append((SONAR_COLOR, "Эхо"))
        if self.has_sonar and self.source == Source.HYBRID and self.mode == Mode.SCAN3D:
            entries.append((ABSORBER_COLOR, "Лидар без эха"))
        if self.source != Source.SONAR:
            entries.append((TARGET_COLOR, "Новый объект"))
        self.legend.setText(" &nbsp; ".join(f'<span style="color:{color}">●</span> {label}'
                                             for color, label in entries))

    def _set_sound(self, enabled: bool) -> None:
        self.sound.setText("Звук вкл" if enabled else "Звук выкл")
        self.worker.submit("sound", enabled)

    def _level_changed(self) -> None:
        self.worker.submit("level", (self.pitch.value(), self.roll.value()))

    def _show_alignment(self, pitch: float, roll: float) -> None:
        with QSignalBlocker(self.pitch), QSignalBlocker(self.roll):
            self.pitch.setValue(pitch)
            self.roll.setValue(roll)

    def _export_clicked(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Сохранить 3D-карту", "room.ply", "PLY (*.ply)")
        if chosen:
            path = Path(chosen)
            self.worker.submit("export", path if path.suffix.lower() == ".ply" else Path(chosen + ".ply"))

    def _show_notice(self, message: str) -> None:
        self.notice.setStyleSheet("")
        self._notice(message)

    def _show_error(self, message: str) -> None:
        self.notice.setStyleSheet("color: #ffad9b")
        self._notice(message)

    def _notice(self, message: str) -> None:
        self._last_notice = message
        self.notice.setToolTip(message)
        self._update_notice_width()
        QTimer.singleShot(6500, lambda: self._clear_notice(message))

    def _update_notice_width(self) -> None:
        self.notice.setText(self.notice.fontMetrics().elidedText(
            self._last_notice, Qt.TextElideMode.ElideRight, self.notice.width()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_notice_width()

    def _clear_notice(self, message: str) -> None:
        if self._last_notice == message:
            self._last_notice = ""
            self.notice.clear()
            self.notice.setToolTip("")

    def _show_scene(self, scene: Scene) -> None:
        if scene.mode != self.mode or scene.range.cm != self._ranges[self.mode]:
            return
        if self.has_sonar:
            self.source_hint.setText("Сонар выключен · режим лидар" if self.source == Source.LIDAR else
                                     scene.echo_status if self._motion_state == "running" else
                                     "Сонар включён · для измерений нажмите «Пуск»")
        if self._motion_state != "running":
            background_text = ("Фон записан. Нажмите «Пуск»." if scene.background_ready
                               else "Освободите сектор, запустите сканирование и запомните фон.")
        elif scene.calibration_passes is not None:
            unit = "Слои" if self.mode == Mode.SCAN3D else "Проходы"
            background_text = f"{unit}: {scene.calibration_passes}/{scene.calibration_total}. Не меняйте сцену."
        elif scene.background_ready:
            background_text = "Фон записан. Поставьте предмет в сектор."
        else:
            background_text = "Для записи фона нажмите «Запомнить комнату»."
        self.background_info.setText(background_text)
        if self.mode == Mode.RADAR:
            self.radar.set_scene(scene)
            markers = [m for m in scene.markers if m.visible]
            self.raw_info.setText(scene.lidar_status.replace(" со статусом 5", "").replace(" · съёмка с остановкой", ""))
            if self._motion_state != "running":
                self.live.setText("Радар   ·   Сканирование остановлено")
                return
            if scene.calibration_passes is not None:
                status = "Запоминаем фон"
            elif self.source == Source.SONAR:
                status = f"Отметок эха: {len(scene.sonar)}"
            else:
                status = f"Объектов: {len(markers)}"
                if self.source == Source.SONAR:
                    status = f"Отметок эха: {len(scene.sonar)}"
                elif self.has_sonar and self.source == Source.HYBRID:
                    status += f" · Эхо: {sum(m.echo_confirmed for m in markers)}"
                if markers and self.source != Source.SONAR:
                    closest = min((m.center[0]**2 + m.center[1]**2)**0.5 for m in markers)
                    status += f"   ·   Ближайший: {closest*100:.0f} см"
            if scene.yaw is not None and scene.pitch is not None:
                status += f"   ·   Азимут {scene.yaw:+.0f}°   ·   Привод {RADAR_TILT_BASE - scene.pitch:.0f}°"
            else:
                status += "   ·   Ожидание данных"
            self.live.setText(status)
            self.live.setToolTip(scene.lidar_status)
        else:
            self.room.set_scene(scene)
            self.save.setEnabled(scene.confirmed_voxels > 0 and self.source != Source.SONAR)
            size = f"{scene.range.voxel * 100:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            angles = "" if scene.pitch is None or scene.yaw is None else f"   ·   Азимут {scene.yaw:+.0f}°   ·   Высота {scene.pitch:+.0f}°"
            self.room_info.setText(f"Воксель {size} см · Подтверждено: {scene.confirmed_voxels}")
            if self.source == Source.SONAR:
                self.room_info.setText("Ультразвуковые отметки · лидар выключен")
                self.live.setText(f"3D-карта   ·   Отметок эха: {len(scene.sonar)}{angles}")
            else:
                self.live.setText(f"3D-карта   ·   Фон: {len(scene.lidar)} · Новые точки: {len(scene.foreground)}{angles}")
            if scene.calibration_passes is not None:
                self.live.setText(f"3D-карта · Запоминаем фон · {scene.calibration_passes}/{scene.calibration_total}")
            self.live.setToolTip(scene.lidar_status)

    def closeEvent(self, event) -> None:
        self.worker.stop()
        if self.worker.wait(1600):
            event.accept()
        else:
            event.ignore()
            QTimer.singleShot(150, self.close)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan3d", action="store_true")
    parser.add_argument("--port")
    args, qt_args = parser.parse_known_args()
    pg.setConfigOption("antialias", True)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("Сканер пространства")
    app.setFont(QFont("Segoe UI" if platform.system() == "Windows" else "Helvetica Neue", 12))
    window = MainWindow()
    if args.scan3d:
        window.modes.button(int(Mode.SCAN3D)).setChecked(True)
    if args.port:
        index = window.port_box.findData(args.port)
        if index < 0:
            window.close()
            parser.error(f"Порт не найден: {args.port}")
        window.port_box.setCurrentIndex(index)
        window._connect_clicked()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

