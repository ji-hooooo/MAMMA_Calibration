# SPDX-License-Identifier: Apache-2.0
"""MAMMA_Calibration window (PySide6).

Command line (all optional)::

    mamma-calibration [--camera NAME=VIDEO ...] [--views VIDEO ...] [--output calibration.yaml]
                      [--result result.json]

``--camera``/``--views`` are the capture videos: they name the cameras (file name
without extension, as MAMMA does) and are what ``Undistort Views`` rewrites.
``--result`` is written when the window closes, for the application that
launched the tool: ``{"calibration": <yaml or "">, "views": {camera: undistorted video}}``.
"""

from __future__ import annotations

import argparse
import sys
import threading
import traceback
from pathlib import Path

from . import __version__, core

TITLE = "MAMMA Calibration"
COL_NAME, COL_LENS, COL_LENS_VIDEO, COL_FOCAL, COL_SENSOR, COL_FLOOR, COL_STATUS = range(7)
LENS_VIDEO, LENS_VALUES = "Measure from video", "Enter values"
#: Board presets: (label, (squares across, down, square mm, marker mm), print choice).
PRESETS = (
    ("A2 from 4 × A4 sheets", (6, 4, 90.0, 67.0), "A4"),
    ("A2 single sheet", (7, 5, 80.0, 60.0), ""),
)
CUSTOM = "Custom"
#: Print choices: (label, paper key; "" = one PNG at true size).
PRINTS = (("A4 sheets (PDF)", "A4"), ("A3 sheets (PDF)", "A3"), ("Letter sheets (PDF)", "Letter"),
          ("One image (PNG)", ""))
VIDEO_FILTER = "Videos (%s);;All files (*)" % " ".join("*" + s for s in core.VIDEO_SUFFIXES)

# Colours (dark theme, teal accent).
BG, CARD, FIELD, BORDER = "#16181d", "#1f2229", "#272b33", "#343a45"
TEXT, MUTED, ACCENT, ACCENT_DARK = "#e6e8eb", "#8b93a1", "#2dd4bf", "#14b8a6"
GOOD, WARN, BAD = "#34d399", "#f5a524", "#f87171"

STYLE = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}
QToolTip {{ background: {FIELD}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QFrame#Card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#Card QLabel, QWidget#PathCell {{ background: transparent; }}
QLabel#Title {{ font-size: 20px; font-weight: 600; }}
QLabel#Subtitle, QLabel#Hint {{ color: {MUTED}; }}
QFrame#Card QLabel#StepNumber {{ background: {ACCENT}; color: {BG}; border-radius: 12px; font-weight: 700;
                     min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px; }}
QLabel#StepTitle {{ font-size: 15px; font-weight: 600; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 8px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {FIELD}; selection-background-color: {ACCENT_DARK}; }}
QPushButton, QToolButton {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px;
                            padding: 6px 14px; }}
QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #5b6270; border-color: #2a2e36; }}
QPushButton#Primary {{ background: {ACCENT}; color: {BG}; border: none; font-weight: 700;
                       padding: 9px 28px; font-size: 14px; }}
QPushButton#Primary:hover {{ background: {ACCENT_DARK}; }}
QPushButton#Primary:disabled {{ background: #2f5f5a; color: #9fb7b3; }}
QPushButton#Warn {{ border-color: {WARN}; color: {WARN}; }}
QToolButton#Cell {{ padding: 2px 8px; }}
QTableWidget {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 6px;
               gridline-color: {BORDER}; selection-background-color: #23443f; }}
QHeaderView::section {{ background: {CARD}; color: {MUTED}; border: none;
                        border-bottom: 1px solid {BORDER}; padding: 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {CARD}; border: none; }}
QPlainTextEdit {{ background: #111317; border: 1px solid {BORDER}; border-radius: 6px;
                  font-family: monospace; font-size: 12px; color: {MUTED}; }}
QProgressBar {{ background: {FIELD}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
"""

HELP_HTML = """
<h3>What to film</h3>
<p>Keep every camera's zoom, focus and resolution exactly as for the real capture,
and do not move the cameras afterwards.</p>
<ol>
<li><b>Print the board.</b> The default preset splits an A2 board over 4 A4 sheets:
<i>Save for Printing</i>, print the PDF at 100&nbsp;% / actual size (no "fit to page") and check the
100&nbsp;mm bar with a ruler. Cut each sheet along the grey lines marked CUT, butt the sheets edge to edge
(A1 A2 / B1 B2) and tape them on the back, on something flat and rigid. Measure one square and enter the real size.</li>
<li><b>Lens video</b> (per camera, ~20&nbsp;s). Hold the board up and move it slowly through the
whole picture &mdash; centre, edges and <b>all four corners</b> &mdash; tilting it different ways.
Keep it sharp. If you know the lens, choose <i>Enter values</i> instead.</li>
<li><b>Floor video</b> (all cameras, a few seconds). Lay the board flat, face up, in the middle of
the capture area so every camera sees all of it.</li>
</ol>
<h3>Result</h3>
<p>The board centre on the floor becomes the origin, the floor is z&nbsp;=&nbsp;0 and Z points up (metres).
Errors under 1&nbsp;px are good. If a lens shows distortion, use <i>Undistort Views</i>
and give MAMMA the corrected videos.</p>
"""


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="mamma-calibration", description="Make a MAMMA calibration YAML.")
    parser.add_argument("--camera", action="append", default=[], metavar="NAME=VIDEO")
    parser.add_argument("--views", nargs="*", default=[], metavar="VIDEO")
    parser.add_argument("--output", default="", help="where to save the YAML")
    parser.add_argument("--result", default="", help="JSON written on close for a host application")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    cameras = []
    for item in args.camera:
        name, sep, video = item.partition("=")
        if not sep:
            parser.error("--camera takes NAME=VIDEO")
        cameras.append((name.strip(), video.strip()))
    cameras += [(Path(v).stem, v) for v in args.views]
    return cameras, args.output, args.result


def main(argv=None) -> int:
    from PySide6 import QtWidgets

    cameras, output, result = parse_args(sys.argv[1:] if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = build_window(cameras, output, result)
    window.show()
    return app.exec()


def grade(value, good, warn):
    """Colour for an error value: good / warn / bad."""

    return GOOD if value <= good else WARN if value <= warn else BAD


def build_window(cameras, output="", result_path=""):  # pragma: no cover - needs a display
    from PySide6 import QtCore, QtGui, QtWidgets

    class Signals(QtCore.QObject):
        progress = QtCore.Signal(str)
        finished = QtCore.Signal(object, object)  # (callback, value or exception)

    class PathCell(QtWidgets.QWidget):
        """A video cell: file name (full path in the tooltip) and a '…' button."""

        changed = QtCore.Signal()

        def __init__(self, caption):
            super().__init__()
            self._path = ""
            self.caption = caption
            self.setObjectName("PathCell")
            row = QtWidgets.QHBoxLayout(self)
            row.setContentsMargins(6, 2, 4, 2)
            self.label = QtWidgets.QLabel()
            self.label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
            row.addWidget(self.label, 1)
            button = QtWidgets.QToolButton()
            button.setObjectName("Cell")
            button.setText("…")
            button.setToolTip("Choose video")
            button.clicked.connect(self.pick)
            row.addWidget(button)
            self.set_path("")

        def path(self):
            return self._path

        def set_path(self, path):
            self._path = str(path or "")
            self.label.setText(Path(self._path).name if self._path else "— choose —")
            self.label.setStyleSheet("" if self._path else "color:%s;" % MUTED)
            self.setToolTip(self._path)
            self.changed.emit()

        def pick(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self.caption, self._path, VIDEO_FILTER)
            if path:
                self.set_path(path)

    def card(number, title, hint):
        frame = QtWidgets.QFrame()
        frame.setObjectName("Card")
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)
        if number:
            badge = QtWidgets.QLabel(str(number))
            badge.setObjectName("StepNumber")
            badge.setAlignment(QtCore.Qt.AlignCenter)
            head.addWidget(badge)
        name = QtWidgets.QLabel(title)
        name.setObjectName("StepTitle")
        head.addWidget(name)
        if hint:
            tip = QtWidgets.QLabel(hint)
            tip.setObjectName("Hint")
            head.addWidget(tip, 1)
        else:
            head.addStretch(1)
        layout.addLayout(head)
        return frame, layout, head

    def labelled(widget, text):
        box = QtWidgets.QVBoxLayout()
        box.setSpacing(4)
        caption = QtWidgets.QLabel(text)
        caption.setObjectName("Hint")
        box.addWidget(caption)
        box.addWidget(widget)
        return box

    class Window(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(TITLE)
            self.setStyleSheet(STYLE)
            self.resize(1180, 900)
            self.results = []  # CameraResult of the last Calculate
            self.views = {}  # camera -> capture video (for Undistort Views)
            self.undistorted = {}  # camera -> undistorted video
            self.saved_yaml = ""
            self.busy = False
            self.signals = Signals()
            self.signals.progress.connect(self.progress)
            self.signals.finished.connect(self._deliver)  # bound method: runs on the UI thread

            root = QtWidgets.QVBoxLayout(self)
            root.setContentsMargins(20, 16, 20, 16)
            root.setSpacing(12)

            # -- header ----------------------------------------------------
            header = QtWidgets.QHBoxLayout()
            titles = QtWidgets.QVBoxLayout()
            titles.setSpacing(2)
            title = QtWidgets.QLabel(TITLE)
            title.setObjectName("Title")
            subtitle = QtWidgets.QLabel("Camera calibration for MAMMA from ChArUco board videos  ·  v" + __version__)
            subtitle.setObjectName("Subtitle")
            titles.addWidget(title)
            titles.addWidget(subtitle)
            header.addLayout(titles, 1)
            how = QtWidgets.QPushButton("How to film?")
            how.clicked.connect(self.show_help)
            header.addWidget(how, 0, QtCore.Qt.AlignVCenter)
            root.addLayout(header)

            # -- 1. board ----------------------------------------------------
            frame, layout, _ = card(1, "Board", "Print it at 100 %, then enter the size you measure.")
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(14)
            self.preset = QtWidgets.QComboBox()
            self.preset.addItems([p[0] for p in PRESETS] + [CUSTOM])
            row.addLayout(labelled(self.preset, "Preset"))
            _label, (sx, sy, sq, mk), _paper = PRESETS[0]
            self.squares_x = self._spin(row, "Squares across", sx)
            self.squares_y = self._spin(row, "Squares down", sy)
            self.square_mm = self._dspin(row, "Square size", sq)
            self.marker_mm = self._dspin(row, "Marker size", mk)
            self.board_size = QtWidgets.QLabel()
            self.board_size.setObjectName("Hint")
            row.addLayout(labelled(self.board_size, "Board"))
            row.addStretch(1)
            self.print_on = QtWidgets.QComboBox()
            self.print_on.addItems([p[0] for p in PRINTS])
            row.addLayout(labelled(self.print_on, "Print on"))
            save_board = QtWidgets.QPushButton("Save for Printing…")
            row.addWidget(save_board, 0, QtCore.Qt.AlignBottom)
            save_board.clicked.connect(self.save_board)
            self._applying = False
            self.preset.currentIndexChanged.connect(self.apply_preset)
            self.print_on.currentIndexChanged.connect(lambda _i: self.update_board_size())
            for spin in (self.squares_x, self.squares_y, self.square_mm, self.marker_mm):
                spin.valueChanged.connect(self.board_edited)
            layout.addLayout(row)
            root.addWidget(frame)

            # -- 2. cameras ----------------------------------------------------
            frame, layout, head = card(2, "Cameras", "One row per camera. The name must match its capture video.")
            self.camera_count = QtWidgets.QLabel()
            self.camera_count.setObjectName("Hint")
            head.addWidget(self.camera_count)
            self.table = QtWidgets.QTableWidget(0, 7)
            self.table.setHorizontalHeaderLabels(
                ["Camera", "Lens", "Lens video", "Focal mm", "Sensor W mm", "Floor video", "Status"])
            self.table.horizontalHeaderItem(COL_SENSOR).setToolTip("Sensor width in mm (36 for full frame)")
            self.table.verticalHeader().setVisible(False)
            self.table.verticalHeader().setDefaultSectionSize(40)
            self.table.setShowGrid(False)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            header_view = self.table.horizontalHeader()
            header_view.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            for col, width in ((COL_NAME, 130), (COL_LENS, 170), (COL_FOCAL, 95), (COL_SENSOR, 120),
                               (COL_STATUS, 150)):
                self.table.setColumnWidth(col, width)
            header_view.setSectionResizeMode(COL_LENS_VIDEO, QtWidgets.QHeaderView.Stretch)
            header_view.setSectionResizeMode(COL_FLOOR, QtWidgets.QHeaderView.Stretch)
            self.table.itemChanged.connect(lambda _item: self.refresh())
            layout.addWidget(self.table, 1)
            buttons = QtWidgets.QHBoxLayout()
            for label, slot, tip in (
                    ("+ Capture Videos…", self.add_views, "Add the videos you will give MAMMA; they name the cameras"),
                    ("+ Camera", lambda: self.add_row(""), "Add a camera by name"),
                    ("Remove", self.remove_rows, "Remove the selected cameras"),
                    ("Lens Videos Folder…", lambda: self.fill_folder(COL_LENS_VIDEO),
                     "Pick a folder; videos named like the cameras are assigned"),
                    ("Floor Videos Folder…", lambda: self.fill_folder(COL_FLOOR),
                     "Pick a folder; videos named like the cameras are assigned")):
                button = QtWidgets.QPushButton(label)
                button.setToolTip(tip)
                button.clicked.connect(slot)
                buttons.addWidget(button)
            buttons.addStretch(1)
            layout.addLayout(buttons)
            root.addWidget(frame, 3)

            # -- 3. calculate ----------------------------------------------------
            frame, layout, _ = card(3, "Calculate", "Writes the YAML MAMMA reads.")
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(8)
            self.output = QtWidgets.QLineEdit(output or self._default_output(cameras))
            self.output.setPlaceholderText("Where to save calibration.yaml")
            row.addWidget(self.output, 1)
            browse = QtWidgets.QPushButton("Browse…")
            browse.clicked.connect(self.pick_output)
            row.addWidget(browse)
            check = QtWidgets.QPushButton("Check YAML…")
            check.setToolTip("Validate any MAMMA YAML (names and resolutions against the capture videos)")
            check.clicked.connect(self.check_yaml)
            row.addWidget(check)
            self.undistort_button = QtWidgets.QPushButton("Undistort Views")
            self.undistort_button.setObjectName("Warn")
            self.undistort_button.setToolTip(
                "Write lens-corrected copies of the capture videos to <video folder>/undistorted/<camera>.mp4.\n"
                "Only cameras measured with lens distortion are rewritten.")
            self.undistort_button.clicked.connect(self.undistort)
            row.addWidget(self.undistort_button)
            self.calculate_button = QtWidgets.QPushButton("Calculate")
            self.calculate_button.setObjectName("Primary")
            self.calculate_button.clicked.connect(self.calculate)
            row.addWidget(self.calculate_button)
            layout.addLayout(row)
            self.progress_bar = QtWidgets.QProgressBar()
            self.progress_bar.setTextVisible(False)
            self.progress_bar.setRange(0, 0)
            self.progress_bar.hide()
            layout.addWidget(self.progress_bar)
            self.status = QtWidgets.QLabel("Add the cameras, then choose their lens and floor videos.")
            self.status.setObjectName("Hint")
            layout.addWidget(self.status)
            self.results_table = QtWidgets.QTableWidget(0, 7)
            self.results_table.setHorizontalHeaderLabels(
                ["Camera", "Resolution", "Lens error", "Floor error", "Height", "Distortion", "Notes"])
            self.results_table.verticalHeader().setVisible(False)
            self.results_table.setShowGrid(False)
            self.results_table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            self.results_table.horizontalHeader().setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
            self.results_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.results_table.hide()
            layout.addWidget(self.results_table, 1)
            log_toggle = QtWidgets.QToolButton()
            log_toggle.setText("▸ Log")
            log_toggle.setCheckable(True)
            log_toggle.setStyleSheet("border:none; color:%s; padding:0;" % MUTED)
            layout.addWidget(log_toggle, 0, QtCore.Qt.AlignLeft)
            self.log_view = QtWidgets.QPlainTextEdit()
            self.log_view.setReadOnly(True)
            self.log_view.setMaximumBlockCount(2000)
            self.log_view.setMaximumHeight(140)
            self.log_view.hide()
            log_toggle.toggled.connect(lambda on: (self.log_view.setVisible(on),
                                                   log_toggle.setText(("▾" if on else "▸") + " Log")))
            layout.addWidget(self.log_view)
            root.addWidget(frame, 0)
            self.calc_frame = frame

            for name, video in cameras:
                self.add_row(name, video)
            self.apply_preset(0)
            self.refresh()

        # -- helpers ----------------------------------------------------
        def _deliver(self, callback, value):
            callback(value)

        def _spin(self, row, label, value):
            spin = QtWidgets.QSpinBox()
            spin.setRange(3, 30)
            spin.setValue(value)
            row.addLayout(labelled(spin, label))
            return spin

        def _dspin(self, row, label, value):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(1.0, 1000.0)
            spin.setDecimals(1)
            spin.setSuffix(" mm")
            spin.setValue(value)
            row.addLayout(labelled(spin, label))
            return spin

        @staticmethod
        def _default_output(cams):
            for _name, video in cams:
                if video:
                    return str(Path(video).parent / "calibration.yaml")
            return ""

        def board(self):
            return core.Board(self.squares_x.value(), self.squares_y.value(),
                              self.square_mm.value() / 1000.0, self.marker_mm.value() / 1000.0)

        def paper(self):
            return PRINTS[self.print_on.currentIndex()][1]

        def apply_preset(self, index):
            if index >= len(PRESETS):
                return
            _label, values, paper = PRESETS[index]
            self._applying = True
            for spin, value in zip((self.squares_x, self.squares_y, self.square_mm, self.marker_mm), values):
                spin.setValue(value)
            self.print_on.setCurrentIndex([p[1] for p in PRINTS].index(paper))
            self._applying = False
            self.update_board_size()

        def board_edited(self):
            if not self._applying:
                values = (self.squares_x.value(), self.squares_y.value(), self.square_mm.value(),
                          self.marker_mm.value())
                match = [i for i, p in enumerate(PRESETS) if p[1] == values]
                self.preset.blockSignals(True)
                self.preset.setCurrentIndex(match[0] if match else len(PRESETS))
                self.preset.blockSignals(False)
            self.update_board_size()

        def update_board_size(self):
            w = self.squares_x.value() * self.square_mm.value()
            h = self.squares_y.value() * self.square_mm.value()
            text = "%.0f × %.0f mm" % (w, h)
            if self.paper():
                try:
                    _page, cols, rows = core.tile_plan(self.board(), self.paper())
                    text += "  ·  %d sheets" % (len(cols) * len(rows))
                except core.CalibrationError as error:
                    text += "  ·  " + str(error)
            self.board_size.setText(text)

        def show_help(self):
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("How to film")
            box.setTextFormat(QtCore.Qt.RichText)
            box.setText(HELP_HTML)
            box.exec()

        def log(self, text):
            self.log_view.appendPlainText(text)

        def progress(self, text):
            self.status.setText(text)
            self.log(text)

        def say(self, text, colour=MUTED):
            self.status.setText(text)
            self.status.setStyleSheet("color:%s;" % colour)

        def error(self, text):
            self.log("ERROR: " + text)
            self.say(text, BAD)
            QtWidgets.QMessageBox.critical(self, TITLE, text)

        def names(self):
            return [self._name(r) for r in range(self.table.rowCount())]

        def _name(self, row):
            item = self.table.item(row, COL_NAME)
            return item.text().strip() if item else ""

        def _cell(self, row, col):
            return self.table.cellWidget(row, col)

        def _values(self, row):
            return self._cell(row, COL_LENS).currentText() == LENS_VALUES

        def row_status(self, row):
            name = self._name(row)
            if not name:
                return "Needs a name", WARN
            try:
                core.check_camera_name(name)
            except core.CalibrationError:
                return "Bad name", BAD
            if self._values(row):
                if not (self._cell(row, COL_FOCAL).value() and self._cell(row, COL_SENSOR).value()):
                    return "Needs lens values", WARN
            elif not self._cell(row, COL_LENS_VIDEO).path():
                return "Needs lens video", WARN
            if not self._cell(row, COL_FLOOR).path():
                return "Needs floor video", WARN
            return "Ready", GOOD

        def refresh(self):
            busy = self.busy
            self.table.blockSignals(True)
            ready = 0
            for row in range(self.table.rowCount()):
                values = self._values(row)
                self._cell(row, COL_LENS_VIDEO).setEnabled(not values)
                self._cell(row, COL_FOCAL).setEnabled(values)
                self._cell(row, COL_SENSOR).setEnabled(values)
                text, colour = self.row_status(row)
                ready += colour == GOOD
                item = QtWidgets.QTableWidgetItem(("●  " if colour == GOOD else "○  ") + text)
                item.setForeground(QtGui.QColor(colour))
                item.setFlags(QtCore.Qt.ItemIsEnabled)
                self.table.setItem(row, COL_STATUS, item)
            self.table.blockSignals(False)
            count = self.table.rowCount()
            self.camera_count.setText("%d of %d ready" % (ready, count) if count else "")
            self.calculate_button.setEnabled(not busy and count > 0 and ready == count)
            self.table.setEnabled(not busy)
            self.undistort_button.setEnabled(not busy and bool(self.pending_undistort()))
            self.undistort_button.setVisible(any(r.distorted for r in self.results))
            self.progress_bar.setVisible(busy)

        # -- camera rows ----------------------------------------------
        def add_row(self, name, view=""):
            self.table.blockSignals(True)
            row = self.table.rowCount()
            self.table.insertRow(row)
            item = QtWidgets.QTableWidgetItem(name)
            if view:  # named by its capture video: renaming would lose the link
                self.views[name] = view
                item.setToolTip(view)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            self.table.setItem(row, COL_NAME, item)
            combo = QtWidgets.QComboBox()
            combo.addItems([LENS_VIDEO, LENS_VALUES])
            combo.currentIndexChanged.connect(lambda _i: self.refresh())
            self.table.setCellWidget(row, COL_LENS, combo)
            for col, caption in ((COL_LENS_VIDEO, "Lens video"), (COL_FLOOR, "Floor video")):
                cell = PathCell("%s for %s" % (caption, name or "camera"))
                cell.changed.connect(self.refresh)
                self.table.setCellWidget(row, col, cell)
            for col, top in ((COL_FOCAL, 2000.0), (COL_SENSOR, 100.0)):
                spin = QtWidgets.QDoubleSpinBox()
                spin.setRange(0.0, top)
                spin.setDecimals(2)
                spin.setSpecialValueText("—")
                spin.valueChanged.connect(lambda _v: self.refresh())
                self.table.setCellWidget(row, col, spin)
            self.table.blockSignals(False)
            self.refresh()

        def add_views(self):
            files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Capture videos (one per camera)", "", VIDEO_FILTER)
            known = set(self.names())
            for path in files:
                name = Path(path).stem
                if name in known:
                    self.views[name] = path
                    continue
                self.add_row(name, path)
                known.add(name)
            if files and not self.output.text().strip():
                self.output.setText(str(Path(files[0]).parent / "calibration.yaml"))

        def remove_rows(self):
            for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
                self.views.pop(self._name(row), None)
                self.table.removeRow(row)
            self.refresh()

        def fill_folder(self, col):
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with one video per camera (same names)")
            if not folder:
                return
            found = core.match_videos(folder, self.names())
            for row, name in enumerate(self.names()):
                if name in found:
                    self._cell(row, col).set_path(found[name])
            missing = [n for n in self.names() if n not in found]
            self.say("%d camera(s) matched%s" % (len(found), "; no video for " + ", ".join(missing) if missing else ""),
                     WARN if missing else GOOD)
            self.refresh()

        def pick_output(self):
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save calibration", self.output.text(),
                                                            "YAML (*.yaml *.yml)")
            if path:
                self.output.setText(path if path.lower().endswith((".yaml", ".yml")) else path + ".yaml")

        def save_board(self):
            try:
                board = self.board()
            except core.CalibrationError as error:
                return self.error(str(error))
            paper = self.paper()
            stem = "charuco_%dx%d_%gmm" % (board.squares_x, board.squares_y, board.square_m * 1000)
            if paper:
                path, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self, "Save board sheets (print at 100 % / actual size)", stem + "_%s.pdf" % paper, "PDF (*.pdf)")
                if not path:
                    return
                try:
                    count = core.save_board_pdf(board, path, paper)
                except core.CalibrationError as error:
                    return self.error(str(error))
                self.say("Saved %s: %d %s sheets. Print at 100 %% (actual size), check the 100 mm bar, cut along "
                         "the grey lines and join edge to edge." % (Path(path).name, count, paper), GOOD)
            else:
                path, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self, "Save board image (print at 100 %)", stem + ".png", "PNG (*.png)")
                if not path:
                    return
                core.save_board_image(board, path)
                w, h = (v * 1000 + 20 for v in board.size_m)
                self.say("Board saved: %s  (%.0f × %.0f mm, print at 100 %%)" % (Path(path).name, w, h), GOOD)
            self.log("Board saved: " + path)

        # -- background work -------------------------------------------
        def run(self, work, done):
            self.busy = True
            self.refresh()

            def thread():
                try:
                    value = work()
                except Exception as error:  # reported in the window
                    traceback.print_exc()
                    value = error
                self.signals.finished.emit(done, value)

            threading.Thread(target=thread, daemon=True).start()

        def _finish(self):
            self.busy = False
            self.refresh()

        def jobs(self):
            board = self.board()
            names = self.names()
            if len(set(names)) != len(names):
                raise core.CalibrationError("camera names must be unique")
            out = []
            for row, name in enumerate(names):
                core.check_camera_name(name)
                job = {"name": name, "floor_video": self._cell(row, COL_FLOOR).path()}
                if self._values(row):
                    job["focal_mm"] = self._cell(row, COL_FOCAL).value()
                    job["sensor_width_mm"] = self._cell(row, COL_SENSOR).value()
                else:
                    job["lens_video"] = self._cell(row, COL_LENS_VIDEO).path()
                out.append(job)
            return board, out

        def calculate(self):
            output = self.output.text().strip()
            try:
                if not output:
                    raise core.CalibrationError("choose where to save the YAML")
                board, jobs = self.jobs()
            except core.CalibrationError as error:
                return self.error(str(error))
            self.say("Calculating %d camera(s)…" % len(jobs))
            progress = self.signals.progress.emit

            def work():
                results = [core.calibrate_camera(board=board, progress=progress, **job) for job in jobs]
                return results, core.write_yaml(output, results)

            self.run(work, self.calculated)

        def calculated(self, value):
            self._finish()
            if isinstance(value, Exception):
                return self.error(str(value))
            self.results, path = value
            self.saved_yaml = str(path)
            self.undistorted = {}
            self.show_results()
            self.log("Saved %s" % path)
            self.write_result()
            self.refresh()
            bad = [r for r in self.results
                   if r.distorted and Path(self.views.get(r.name, "")).parent.name != "undistorted"]
            self.say("Saved %s" % path, WARN if bad else GOOD)
            if bad:
                lines = "\n".join("  %s: %.1f px" % (r.name, r.distortion_px) for r in bad)
                can = all(self.views.get(r.name) for r in bad)
                QtWidgets.QMessageBox.warning(self, TITLE, (
                    "Saved %s\n\nLens distortion detected:\n%s\n\nMAMMA assumes undistorted (pinhole) videos, and "
                    "the YAML says so. The capture videos of these cameras are the original, distorted ones.\n\n%s") % (
                    path, lines, "Press 'Undistort Views' to write corrected copies and use those." if can else
                    "Add the capture videos (+ Capture Videos…) and press 'Undistort Views', "
                    "or undistort them yourself before running MAMMA."))

        def show_results(self):
            table = self.results_table
            table.setRowCount(len(self.results))
            for row, r in enumerate(self.results):
                cells = [
                    (r.name, TEXT),
                    ("%d × %d" % r.lens.size, MUTED),
                    ("entered" if r.lens.rms_px is None else "%.2f px" % r.lens.rms_px,
                     MUTED if r.lens.rms_px is None else grade(r.lens.rms_px, 0.6, 1.0)),
                    ("%.2f px" % r.floor_rms_px, grade(r.floor_rms_px, 1.0, 2.0)),
                    ("%.2f m" % r.height_m, TEXT),
                    ("%.1f px" % r.distortion_px, WARN if r.distorted else GOOD),
                    ("; ".join(r.notes) or "OK", WARN if r.notes else GOOD),
                ]
                for col, (text, colour) in enumerate(cells):
                    item = QtWidgets.QTableWidgetItem(text)
                    item.setForeground(QtGui.QColor(colour))
                    if r.notes and col == 6:
                        item.setToolTip("\n".join(r.notes))
                    table.setItem(row, col, item)
            table.resizeColumnsToContents()
            table.horizontalHeader().setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
            table.setVisible(bool(self.results))
            self.layout().setStretchFactor(self.calc_frame, 2 if self.results else 0)

        def pending_undistort(self):
            """(result, capture video) of distorted cameras not undistorted yet."""

            return [(r, self.views[r.name]) for r in self.results
                    if r.distorted and self.views.get(r.name) and r.name not in self.undistorted
                    and Path(self.views[r.name]).parent.name != "undistorted"]  # never correct twice

        def undistort(self):
            todo = self.pending_undistort()
            if not todo:
                return
            if not core.find_ffmpeg():
                self.log("ffmpeg not found: writing mp4v video without audio. Install ffmpeg for H.264 + audio.")
            self.say("Undistorting %d video(s)…" % len(todo))
            progress = self.signals.progress.emit

            def work():
                return {r.name: str(core.undistort_video(view, core.undistorted_path(view, r.name), r.lens, progress))
                        for r, view in todo}

            self.run(work, self.undistorted_done)

        def undistorted_done(self, value):
            self._finish()
            if isinstance(value, Exception):
                return self.error(str(value))
            self.undistorted.update(value)
            for name, path in value.items():
                self.views[name] = path
                self.log("Undistorted %s -> %s" % (name, path))
            self.write_result()
            self.say("Undistorted videos written next to the originals, in undistorted/", GOOD)
            QtWidgets.QMessageBox.information(self, TITLE, "Undistorted videos written:\n" + "\n".join(value.values()))
            self.refresh()

        def check_yaml(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Check a MAMMA YAML", self.output.text(),
                                                            "YAML (*.yaml *.yml)")
            if not path:
                return
            sizes = {}
            for name, video in self.views.items():
                try:
                    sizes[name] = core.video_size(video)
                except core.CalibrationError:
                    pass
            problems = core.check_yaml(path, sizes)
            text = "\n".join(problems) or "OK: %s is a valid MAMMA calibration%s." % (
                Path(path).name, " for these videos" if sizes else "")
            self.log(text)
            self.say(problems[0] if problems else text, BAD if problems else GOOD)
            (QtWidgets.QMessageBox.warning if problems else QtWidgets.QMessageBox.information)(self, TITLE, text)

        def write_result(self):
            if result_path:
                core.write_result(result_path, self.saved_yaml, self.undistorted)

        def closeEvent(self, event):
            if self.busy and QtWidgets.QMessageBox.question(
                    self, TITLE, "Still working. Close anyway?") != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self.write_result()
            event.accept()

    return Window()
