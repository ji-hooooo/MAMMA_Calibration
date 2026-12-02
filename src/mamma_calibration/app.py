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
COL_NAME, COL_LENS, COL_LENS_VIDEO, COL_FOCAL, COL_SENSOR, COL_FLOOR = range(6)
LENS_VIDEO, LENS_VALUES = "Video", "Values"
VIDEO_FILTER = "Videos (%s);;All files (*)" % " ".join("*" + s for s in core.VIDEO_SUFFIXES)

HELP = (
    "1. Print the board at 100 % (Save Board Image), glue it to something flat and measure one square.\n"
    "2. Lens, per camera: 'Video' = hold the board up and move/tilt it slowly over the whole frame, "
    "including the four corners (about 20 s). Or 'Values' = focal length and sensor width in mm "
    "(no distortion assumed).\n"
    "3. Floor, per camera: lay the board flat, face up, in the middle of the capture area so every camera "
    "sees all of it, and film a few seconds. Do not move the cameras or change zoom afterwards.\n"
    "4. Calculate writes the YAML. The board centre becomes the origin, the floor z = 0, Z up."
)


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
    window = build_window(cameras, output, result)
    window.show()
    return app.exec()


def build_window(cameras, output="", result_path=""):  # pragma: no cover - needs a display
    from PySide6 import QtCore, QtGui, QtWidgets

    class Signals(QtCore.QObject):
        progress = QtCore.Signal(str)
        finished = QtCore.Signal(object, object)  # (callback, value or exception)

    class Window(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(TITLE)
            self.resize(1100, 820)
            self.results = []  # CameraResult of the last Calculate
            self.views = {}  # camera -> capture video (for Undistort Views)
            self.undistorted = {}  # camera -> undistorted video
            self.saved_yaml = ""
            self.busy = False
            self.signals = Signals()
            self.signals.progress.connect(self.log)
            self.signals.finished.connect(self._deliver)  # bound method: runs on the UI thread
            root = QtWidgets.QVBoxLayout(self)

            help_label = QtWidgets.QLabel(HELP)
            help_label.setWordWrap(True)
            root.addWidget(help_label)

            # -- 1. board ------------------------------------------------
            board_box = QtWidgets.QGroupBox("1. Board (ChArUco, DICT_5X5_100)")
            row = QtWidgets.QHBoxLayout(board_box)
            default = core.Board()
            self.squares_x = self._spin(row, "Squares X", default.squares_x)
            self.squares_y = self._spin(row, "Squares Y", default.squares_y)
            self.square_mm = self._dspin(row, "Square (mm)", default.square_m * 1000)
            self.marker_mm = self._dspin(row, "Marker (mm)", default.marker_m * 1000)
            save_board = QtWidgets.QPushButton("Save Board Image…")
            save_board.clicked.connect(self.save_board)
            row.addWidget(save_board)
            row.addStretch(1)
            root.addWidget(board_box)

            # -- 2. cameras ----------------------------------------------
            cam_box = QtWidgets.QGroupBox("2. Cameras (double-click a video cell to choose a file)")
            cam_layout = QtWidgets.QVBoxLayout(cam_box)
            self.table = QtWidgets.QTableWidget(0, 6)
            self.table.setHorizontalHeaderLabels(
                ["Camera", "Lens", "Lens video", "Focal (mm)", "Sensor W (mm)", "Floor video"])
            self.table.horizontalHeaderItem(COL_SENSOR).setToolTip("Sensor width in mm (e.g. 36 for full frame)")
            header = self.table.horizontalHeader()
            header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
            header.setSectionResizeMode(COL_LENS_VIDEO, QtWidgets.QHeaderView.Stretch)
            header.setSectionResizeMode(COL_FLOOR, QtWidgets.QHeaderView.Stretch)
            self.table.cellDoubleClicked.connect(self.pick_cell_video)
            cam_layout.addWidget(self.table)
            buttons = QtWidgets.QHBoxLayout()
            for label, slot in (("Add Capture Videos…", self.add_views), ("Add Camera", lambda: self.add_row("")),
                                ("Remove", self.remove_rows), ("Lens Videos Folder…", lambda: self.fill_folder(COL_LENS_VIDEO)),
                                ("Floor Videos Folder…", lambda: self.fill_folder(COL_FLOOR))):
                button = QtWidgets.QPushButton(label)
                button.clicked.connect(slot)
                buttons.addWidget(button)
            buttons.addStretch(1)
            cam_layout.addLayout(buttons)
            root.addWidget(cam_box, 2)

            # -- 3. save + calculate -------------------------------------
            out_box = QtWidgets.QGroupBox("3. Calculate and save")
            out_layout = QtWidgets.QHBoxLayout(out_box)
            out_layout.addWidget(QtWidgets.QLabel("YAML"))
            self.output = QtWidgets.QLineEdit(output or self._default_output(cameras))
            out_layout.addWidget(self.output, 1)
            browse = QtWidgets.QPushButton("Browse…")
            browse.clicked.connect(self.pick_output)
            out_layout.addWidget(browse)
            self.calculate_button = QtWidgets.QPushButton("Calculate")
            self.calculate_button.setDefault(True)
            self.calculate_button.clicked.connect(self.calculate)
            out_layout.addWidget(self.calculate_button)
            self.undistort_button = QtWidgets.QPushButton("Undistort Views")
            self.undistort_button.setToolTip(
                "Write lens-corrected copies of the capture videos to <video folder>/undistorted/<camera>.mp4.\n"
                "Only cameras whose lens was measured with distortion are rewritten.")
            self.undistort_button.clicked.connect(self.undistort)
            out_layout.addWidget(self.undistort_button)
            check = QtWidgets.QPushButton("Check YAML…")
            check.clicked.connect(self.check_yaml)
            out_layout.addWidget(check)
            root.addWidget(out_box)

            self.results_table = QtWidgets.QTableWidget(0, 8)
            self.results_table.setHorizontalHeaderLabels(
                ["Camera", "Resolution", "fx (px)", "Lens error (px)", "Floor error (px)", "Height (m)",
                 "Distortion (px)", "Notes"])
            self.results_table.horizontalHeader().setSectionResizeMode(7, QtWidgets.QHeaderView.Stretch)
            self.results_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            root.addWidget(self.results_table, 1)
            self.log_view = QtWidgets.QPlainTextEdit()
            self.log_view.setReadOnly(True)
            self.log_view.setMaximumBlockCount(2000)
            root.addWidget(self.log_view, 1)

            for name, video in cameras:
                self.add_row(name, video)
            self.refresh()

        def _deliver(self, callback, value):
            callback(value)

        # -- widgets helpers --------------------------------------------
        def _spin(self, row, label, value):
            row.addWidget(QtWidgets.QLabel(label))
            spin = QtWidgets.QSpinBox()
            spin.setRange(3, 30)
            spin.setValue(value)
            row.addWidget(spin)
            return spin

        def _dspin(self, row, label, value):
            row.addWidget(QtWidgets.QLabel(label))
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(1.0, 1000.0)
            spin.setDecimals(2)
            spin.setValue(value)
            row.addWidget(spin)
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

        def log(self, text):
            self.log_view.appendPlainText(text)

        def error(self, text):
            self.log("ERROR: " + text)
            QtWidgets.QMessageBox.critical(self, TITLE, text)

        def names(self):
            return [self._text(r, COL_NAME) for r in range(self.table.rowCount())]

        def _text(self, row, col):
            item = self.table.item(row, col)
            return item.text().strip() if item else ""

        def _set(self, row, col, text):
            self.table.setItem(row, col, QtWidgets.QTableWidgetItem(str(text)))

        def refresh(self):
            busy = self.busy
            for widget in (self.calculate_button, self.table):
                widget.setEnabled(not busy)
            self.undistort_button.setEnabled(not busy and bool(self.pending_undistort()))
            for row in range(self.table.rowCount()):
                combo = self.table.cellWidget(row, COL_LENS)
                values = combo is not None and combo.currentText() == LENS_VALUES
                for col, on in ((COL_LENS_VIDEO, not values), (COL_FOCAL, values), (COL_SENSOR, values)):
                    item = self.table.item(row, col)
                    if item is not None:
                        flags = item.flags()
                        item.setFlags(flags | QtCore.Qt.ItemIsEnabled if on else flags & ~QtCore.Qt.ItemIsEnabled)

        # -- camera rows ----------------------------------------------
        def add_row(self, name, view=""):
            row = self.table.rowCount()
            self.table.insertRow(row)
            self._set(row, COL_NAME, name)
            if view:  # named by its capture video: renaming would lose the link
                self.views[name] = view
                item = self.table.item(row, COL_NAME)
                item.setToolTip(view)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            combo = QtWidgets.QComboBox()
            combo.addItems([LENS_VIDEO, LENS_VALUES])
            combo.currentIndexChanged.connect(lambda _i: self.refresh())
            self.table.setCellWidget(row, COL_LENS, combo)
            for col in (COL_LENS_VIDEO, COL_FLOOR):
                self._set(row, col, "")
            self._set(row, COL_FOCAL, "")
            self._set(row, COL_SENSOR, "")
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
                self.views.pop(self._text(row, COL_NAME), None)
                self.table.removeRow(row)
            self.refresh()

        def pick_cell_video(self, row, col):
            if col not in (COL_LENS_VIDEO, COL_FLOOR):
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose video", self._text(row, col), VIDEO_FILTER)
            if path:
                self._set(row, col, path)
                self.refresh()

        def fill_folder(self, col):
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with one video per camera (same names)")
            if not folder:
                return
            found = core.match_videos(folder, self.names())
            for row, name in enumerate(self.names()):
                if name in found:
                    self._set(row, col, found[name])
            missing = [n for n in self.names() if n not in found]
            self.log("%d camera(s) matched in %s%s" % (len(found), folder,
                                                       "; no video for: " + ", ".join(missing) if missing else ""))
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
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save board image (print at 100 %)", "charuco_%dx%d_%gmm.png"
                % (board.squares_x, board.squares_y, board.square_m * 1000), "PNG (*.png)")
            if path:
                core.save_board_image(board, path)
                w, h = (v * 1000 + 20 for v in board.size_m)
                self.log("Board saved: %s (%.0f x %.0f mm at 300 dpi; print at 100 %%, no 'fit to page')"
                         % (path, w, h))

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
            if not names:
                raise core.CalibrationError("add the cameras first (Add Capture Videos or Add Camera)")
            if len(set(names)) != len(names):
                raise core.CalibrationError("camera names must be unique")
            out = []
            for row, name in enumerate(names):
                core.check_camera_name(name)
                values = self.table.cellWidget(row, COL_LENS).currentText() == LENS_VALUES
                job = {"name": name, "floor_video": self._text(row, COL_FLOOR)}
                if values:
                    try:
                        job["focal_mm"] = float(self._text(row, COL_FOCAL))
                        job["sensor_width_mm"] = float(self._text(row, COL_SENSOR))
                    except ValueError:
                        raise core.CalibrationError("%s: enter focal length and sensor width in mm" % name)
                else:
                    job["lens_video"] = self._text(row, COL_LENS_VIDEO)
                    if not job["lens_video"]:
                        raise core.CalibrationError("%s: choose its lens video (or switch Lens to Values)" % name)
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
            self.log("Calculating %d camera(s)…" % len(jobs))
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
            if bad:
                lines = "\n".join("  %s: %.1f px" % (r.name, r.distortion_px) for r in bad)
                can = all(self.views.get(r.name) for r in bad)
                QtWidgets.QMessageBox.warning(self, TITLE, (
                    "Lens distortion detected:\n%s\n\nMAMMA assumes undistorted (pinhole) videos, and the YAML "
                    "says so. The capture videos of these cameras are the original, distorted ones.\n\n%s") % (
                    lines, "Press 'Undistort Views' to write corrected copies and use those." if can else
                    "Add the capture videos (Add Capture Videos…) and press 'Undistort Views', "
                    "or undistort them yourself before running MAMMA."))

        def show_results(self):
            table = self.results_table
            table.setRowCount(len(self.results))
            for row, r in enumerate(self.results):
                cells = [r.name, "%dx%d" % r.lens.size, "%.1f" % r.lens.matrix[0, 0],
                         "-" if r.lens.rms_px is None else "%.2f" % r.lens.rms_px, "%.2f" % r.floor_rms_px,
                         "%.2f" % r.height_m, "%.1f" % r.distortion_px, "; ".join(r.notes)]
                for col, text in enumerate(cells):
                    item = QtWidgets.QTableWidgetItem(text)
                    if col == 6 and r.distorted:
                        item.setForeground(QtGui.QColor("#e0803a"))
                    table.setItem(row, col, item)
            table.resizeColumnsToContents()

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
