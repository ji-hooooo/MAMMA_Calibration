# SPDX-License-Identifier: Apache-2.0
"""Camera calibration for MAMMA multi-view capture, from ChArUco board videos.

Per camera:

* **Lens** — from a video of the board held up and tilted all over the frame
  (``cv2.calibrateCamera``, radtan k1 k2 p1 p2, k3 fixed at 0), or from known
  values (focal length mm + sensor width mm: square pixels, centred principal
  point, no distortion).
* **Placement** — from a video where the board lies flat on the floor and every
  camera sees it (``cv2.solvePnP``, planar IPPE).

World: origin at the floor board's centre, board face is z=0, Z up, +X along the
board's squares-X edge, metres. Each camera is written as its pose in that world
(camera-to-world, Hamilton ``[w, x, y, z]``) in MAMMA's YAML layout
(``capture/loaders/yaml_loader.py``: radtan takes exactly 4 coefficients).

The YAML always carries zero distortion: MAMMA's 3D fit is pinhole, so videos
with real lens distortion should be undistorted first (:func:`undistort_video`,
which keeps the camera matrix so the YAML stays valid for the new video).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

#: Every board this tool prints and detects uses this ArUco dictionary.
DICTIONARY = cv2.aruco.DICT_5X5_100
#: Corner shift (px) at the image border above which a lens counts as distorted.
DISTORTION_WARN_PX = 1.5
#: Minimum ChArUco corners for a frame to be used.
MIN_CORNERS = 8
#: Minimum good frames for a lens measurement.
MIN_LENS_VIEWS = 6
PINHOLE_RMS_RATIO = 1.1  # pinhole fit this close to the distorted one = no distortion
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mxf", ".webm")

Progress = Optional[Callable[[str], None]]


class CalibrationError(RuntimeError):
    """A camera could not be calibrated; the message says what to fix."""


@dataclass(frozen=True)
class Board:
    squares_x: int = 7
    squares_y: int = 5
    square_m: float = 0.080
    marker_m: float = 0.060

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise CalibrationError("the board needs at least 3x3 squares")
        if not 0 < self.marker_m < self.square_m:
            raise CalibrationError("marker size must be positive and smaller than the square size")

    def cv(self):
        dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_m, self.marker_m, dictionary)

    @property
    def size_m(self) -> tuple:
        return self.squares_x * self.square_m, self.squares_y * self.square_m


@dataclass
class Lens:
    size: tuple  # (width, height) px
    matrix: np.ndarray  # 3x3
    dist: np.ndarray  # k1 k2 p1 p2
    rms_px: Optional[float] = None  # None: entered values, not measured
    views: int = 0
    points: Optional[np.ndarray] = None  # every board corner seen while measuring (Nx2 px)

    def coverage(self) -> float:
        """Share of the four image corner zones (outer 20 %) the board reached, 0..1."""

        if self.points is None or not len(self.points):
            return 1.0
        w, h = self.size
        x, y = self.points[:, 0] / w, self.points[:, 1] / h
        zones = [((x < 0.2) & (y < 0.2)), ((x > 0.8) & (y < 0.2)), ((x < 0.2) & (y > 0.8)), ((x > 0.8) & (y > 0.8))]
        return sum(bool(z.any()) for z in zones) / 4.0


@dataclass
class CameraResult:
    name: str
    lens: Lens
    rotation: np.ndarray  # camera-to-world 3x3
    position: np.ndarray  # camera centre in world, metres
    floor_rms_px: float
    distortion_px: float
    notes: list = field(default_factory=list)

    @property
    def height_m(self) -> float:
        return float(self.position[2])

    @property
    def distorted(self) -> bool:
        return self.distortion_px > DISTORTION_WARN_PX


# -- board image -------------------------------------------------------------

def board_image(board: Board, dpi: int = 300) -> np.ndarray:
    """The board at true print size for ``dpi`` (white 10 mm margin)."""

    px_per_m = dpi / 0.0254
    margin = int(round(0.010 * px_per_m))
    w, h = (int(round(v * px_per_m)) for v in board.size_m)
    image = board.cv().generateImage((w, h), marginSize=0, borderBits=1)
    return cv2.copyMakeBorder(image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)


def save_board_image(board: Board, path: str | Path, dpi: int = 300) -> Path:
    path = Path(path)
    ok, data = cv2.imencode(".png", board_image(board, dpi), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise CalibrationError("could not encode the board image")
    path.write_bytes(_png_with_dpi(data.tobytes(), dpi))
    return path


def _png_with_dpi(png: bytes, dpi: int) -> bytes:
    """Insert a pHYs chunk so printers use the true size."""

    import struct
    import zlib

    ppm = int(round(dpi / 0.0254))
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    return png[:33] + chunk + png[33:]  # right after the 8-byte signature + 25-byte IHDR



# -- board on printer sheets ---------------------------------------------------

#: Sheet sizes (mm, landscape) and the unprinted border kept on every side.
PAPERS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0), "Letter": (279.4, 215.9)}
PRINT_MARGIN_MM = 10.0


def _groups(count: int, per: int) -> list:
    """Split ``count`` squares into runs of at most ``per``, as even as possible."""

    tiles = -(-count // per)
    base, extra = divmod(count, tiles)
    out, start = [], 0
    for i in range(tiles):
        size = base + (1 if i < extra else 0)
        out.append((start, start + size))
        start += size
    return out


def tile_plan(board: Board, paper: str = "A4") -> tuple:
    """``(page_mm, column runs, row runs)``: the board cut on square edges into sheets.

    Both sheet orientations are tried; the one needing fewer sheets wins.
    """

    if paper not in PAPERS:
        raise CalibrationError("unknown paper %r" % paper)
    s = board.square_m * 1000.0
    best = None
    for page in (PAPERS[paper], PAPERS[paper][::-1]):
        across = int((page[0] - 2 * PRINT_MARGIN_MM) // s)
        down = int((page[1] - 2 * PRINT_MARGIN_MM) // s)
        if across < 1 or down < 1:
            continue
        plan = (page, _groups(board.squares_x, across), _groups(board.squares_y, down))
        if best is None or len(plan[1]) * len(plan[2]) < len(best[1]) * len(best[2]):
            best = plan
    if best is None:
        raise CalibrationError("a %g mm square does not fit on %s paper" % (s, paper))
    return best


def board_pages(board: Board, paper: str = "A4", dpi: int = 300) -> list:
    """One grayscale page image per sheet: ``(name, page, (x, y) of the board part in px)``."""

    page_mm, cols, rows = tile_plan(board, paper)
    px_mm = dpi / 25.4
    square = int(round(board.square_m * 1000.0 * px_mm))
    full = board.cv().generateImage((board.squares_x * square, board.squares_y * square), marginSize=0,
                                    borderBits=1)
    pw, ph = (int(round(v * px_mm)) for v in page_mm)
    font, grey = cv2.FONT_HERSHEY_SIMPLEX, 110
    k = px_mm / (300 / 25.4)  # text sizes below are for 300 dpi
    big, small, thick = 1.6 * k, 1.05 * k, max(1, int(round(2 * k)))

    def text(page, words, at, scale, colour):
        cv2.putText(page, words, at, font, scale, colour, thick, cv2.LINE_AA)
    pages = []
    for ri, (r0, r1) in enumerate(rows):
        for ci, (c0, c1) in enumerate(cols):
            name = "%s%d" % (chr(ord("A") + ri), ci + 1)
            part = full[r0 * square:r1 * square, c0 * square:c1 * square]
            page = np.full((ph, pw), 255, np.uint8)
            x, y = (pw - part.shape[1]) // 2, (ph - part.shape[0]) // 2
            page[y:y + part.shape[0], x:x + part.shape[1]] = part
            x1, y1 = x + part.shape[1], y + part.shape[0]
            tick, gap = int(6 * px_mm), int(1 * px_mm)
            # seam sides: cut exactly along the board edge, marked by ticks in the margin
            seams = {"left": c0 > 0, "right": c1 < board.squares_x, "top": r0 > 0, "bottom": r1 < board.squares_y}
            for side, on in seams.items():
                if not on:
                    continue
                # hairline just outside the board: cut along it (white squares have no visible edge)
                if side == "left":
                    page[y:y1, x - 1] = 170
                elif side == "right":
                    page[y:y1, x1] = 170
                elif side == "top":
                    page[y - 1, x:x1] = 170
                else:
                    page[y1, x:x1] = 170
                if side in ("left", "right"):
                    cx = x if side == "left" else x1 - 1
                    for cy, d in ((y, -1), (y1 - 1, 1)):
                        cv2.line(page, (cx, cy + d * gap), (cx, cy + d * (gap + tick)), grey, 3)
                    (tw, th), _ = cv2.getTextSize("CUT", font, big, thick)
                    text(page, "CUT", (cx - gap * 2 - tw if side == "left" else cx + gap * 2, (y + y1 + th) // 2),
                         big, grey)
                else:
                    cy = y if side == "top" else y1 - 1
                    for cx, d in ((x, -1), (x1 - 1, 1)):
                        cv2.line(page, (cx + d * gap, cy), (cx + d * (gap + tick), cy), grey, 3)
                    (tw, th), _ = cv2.getTextSize("CUT", font, big, thick)
                    text(page, "CUT", ((x + x1 - tw) // 2, cy - gap * 2 if side == "top" else cy + gap * 2 + th),
                         big, grey)
            label = "%s of %dx%d  |  ChArUco %dx%d, square %g mm, marker %g mm  |  print at 100 %% (actual size)" % (
                name, len(rows), len(cols), board.squares_x, board.squares_y, board.square_m * 1000,
                board.marker_m * 1000)
            text(page, label, (int(PRINT_MARGIN_MM * px_mm * 0.5), int(5 * px_mm)), small, 0)
            order = "  ".join(" ".join("%s%d" % (chr(ord("A") + r), c + 1) for c in range(len(cols)))
                              + (" /" if r < len(rows) - 1 else "") for r in range(len(rows)))
            text(page, "Join edge to edge, tape on the back: " + order,
                 (int(PRINT_MARGIN_MM * px_mm * 0.5), int(9 * px_mm)), small, grey)
            # 100 mm scale bar in the bottom margin
            bx, by = int(PRINT_MARGIN_MM * px_mm * 0.5), ph - int(4 * px_mm)
            cv2.line(page, (bx, by), (bx + int(round(100 * px_mm)), by), 0, 3)
            for t in range(0, 101, 10):
                tx = bx + int(round(t * px_mm))
                cv2.line(page, (tx, by), (tx, by - int((2.5 if t % 50 == 0 else 1.2) * px_mm)), 0, 3)
            text(page, "100 mm - check with a ruler", (bx + int(103 * px_mm), by), small, 0)
            pages.append((name, page, (x, y)))
    return pages


def save_board_pdf(board: Board, path: str | Path, paper: str = "A4", dpi: int = 300) -> int:
    """Write the board split over ``paper`` sheets as a PDF; returns the sheet count."""

    import zlib

    page_mm = tile_plan(board, paper)[0]
    pages = board_pages(board, paper, dpi)
    w_pt, h_pt = (v / 25.4 * 72.0 for v in page_mm)
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None]
    kids = []
    for _name, image, _at in pages:
        data = zlib.compress(image.tobytes(), 9)
        img_id, content_id, page_id = len(objects) + 1, len(objects) + 2, len(objects) + 3
        objects.append(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                       b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n" % (
                           image.shape[1], image.shape[0], len(data)) + data + b"\nendstream")
        draw = b"q %.4f 0 0 %.4f 0 0 cm /Im0 Do Q" % (w_pt, h_pt)
        objects.append(b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream")
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] /Resources << /XObject "
                       b"<< /Im0 %d 0 R >> >> /Contents %d 0 R >>" % (w_pt, h_pt, img_id, content_id))
        kids.append(page_id)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % k for k in kids), len(kids))
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    Path(path).write_bytes(bytes(out))
    return len(pages)

# -- video -------------------------------------------------------------------

def video_size(path: str | Path) -> tuple:
    """(width, height) of the decoded frames (rotation tags applied, unlike the stream header)."""

    capture = _open(path)
    try:
        ok, frame = capture.read()
        if not ok:
            raise CalibrationError("%s has no readable frames" % Path(path).name)
        return frame.shape[1], frame.shape[0]
    finally:
        capture.release()


def _open(path: str | Path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise CalibrationError("cannot open video %s" % Path(path).name)
    return capture


def sample_frames(path: str | Path, count: int):
    """Yield ``(index, frame)`` for up to ``count`` frames spread over the video."""

    capture = _open(path)
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:  # unknown length: read sequentially
            index = 0
            while index < count:
                ok, frame = capture.read()
                if not ok:
                    return
                yield index, frame
                index += 1
            return
        n = min(count, total)
        wanted = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
        position = 0
        for index in wanted:
            if index - position > 30:  # far ahead: seek; close: read through (seek is slow and inexact)
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                position = index
            while position < index:
                if not capture.grab():
                    return
                position += 1
            ok, frame = capture.read()
            position += 1
            if not ok:
                return
            yield index, frame
    finally:
        capture.release()


def make_detector(board: Board):
    """ChArUco detector that also accepts small markers (a floor board seen from 4 m in 4K).

    OpenCV's default drops markers under 3 % of the image size (~29 px at 4K), which loses
    a floor board seen far and flat; 0.5 % keeps them, and false markers are still rejected
    by the dictionary and the board layout.
    """

    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.005
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(board.cv(), cv2.aruco.CharucoParameters(), params)


def detect(board: Board, frame: np.ndarray, detector=None):
    """``(object_points Nx3, image_points Nx2)`` of the visible ChArUco corners, or None."""

    cv_board = board.cv()
    detector = detector or make_detector(board)
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _markers, _marker_ids = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    obj, img = cv_board.matchImagePoints(corners, ids)
    if obj is None or len(obj) < MIN_CORNERS:
        return None
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64)


# -- lens --------------------------------------------------------------------

def lens_from_values(focal_mm: float, sensor_width_mm: float, size: tuple) -> Lens:
    if focal_mm <= 0 or sensor_width_mm <= 0:
        raise CalibrationError("focal length and sensor width must be positive (mm)")
    w, h = size
    f = focal_mm / sensor_width_mm * w
    return Lens(size=(w, h), matrix=np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]]), dist=np.zeros(4))


def lens_from_video(path: str | Path, board: Board, samples: int = 80, progress: Progress = None) -> Lens:
    """Measure the lens from a video of the board moved around the frame."""

    cv_board = board.cv()
    detector = make_detector(board)
    objects, images, size = [], [], None
    for index, frame in sample_frames(path, samples):
        size = (frame.shape[1], frame.shape[0])
        found = detect(board, frame, detector)
        if found is not None:
            objects.append(found[0].astype(np.float32))
            images.append(found[1].astype(np.float32))
        if progress:
            progress("lens %s: frame %d, %d usable" % (Path(path).name, index, len(objects)))
    if size is None:
        raise CalibrationError("%s has no readable frames" % Path(path).name)
    if len(objects) < MIN_LENS_VIEWS:
        raise CalibrationError(
            "%s: the board was found in only %d frames (need %d). Film it closer, in more places and angles."
            % (Path(path).name, len(objects), MIN_LENS_VIEWS))
    rms, matrix, dist, _r, _t = cv2.calibrateCamera(objects, images, size, None, None, flags=cv2.CALIB_FIX_K3)
    dist = np.asarray(dist, dtype=np.float64).ravel()
    # Distortion trades off against focal length when the board misses the frame corners, so a
    # lens that is already straight (phones correct their video) can come out "distorted" with a
    # wrong focal. Keep the distortion only if it explains the board clearly better than a pinhole.
    # ponytail: fixed ratio test; a held-out-frames comparison if this misjudges real lenses
    pin_rms, pin_matrix, _d, _r, _t = cv2.calibrateCamera(
        objects, images, size, None, None,
        flags=cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)
    if pin_rms <= rms * PINHOLE_RMS_RATIO:
        rms, matrix, dist = pin_rms, pin_matrix, np.zeros(4)
    return Lens(size=size, matrix=matrix, dist=np.concatenate([dist, np.zeros(4)])[:4], rms_px=float(rms),
                views=len(objects), points=np.concatenate(images).reshape(-1, 2).astype(np.float64))


def distortion_px(lens: Lens) -> float:
    """How far (px) the lens model moves image points: 0 for a pinhole lens.

    Measured where the board was actually seen: outside that the fitted
    coefficients are an extrapolation and can invent distortion a clean lens
    does not have. Without measured points, the image border is used.
    """

    if not np.any(lens.dist):
        return 0.0
    if lens.points is not None and len(lens.points):
        points = lens.points.reshape(-1, 1, 2)
    else:
        w, h = lens.size
        xs, ys = np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 9)
        border = [(x, y) for x in xs for y in (0, h - 1)] + [(x, y) for y in ys for x in (0, w - 1)]
        points = np.array(border, dtype=np.float64).reshape(-1, 1, 2)
    fixed = cv2.undistortPoints(points, lens.matrix, _dist5(lens.dist), P=lens.matrix)
    return float(np.max(np.linalg.norm(fixed - points, axis=2)))


def _dist5(dist4) -> np.ndarray:
    return np.concatenate([np.asarray(dist4, dtype=np.float64).ravel()[:4], [0.0]])


# -- placement ---------------------------------------------------------------

#: Board frame (x right, y down the printed image, z into the paper) to world (Z up).
_BOARD_TO_WORLD = np.diag([1.0, -1.0, -1.0])


def floor_pose(path: str | Path, board: Board, lens: Lens, samples: int = 40, progress: Progress = None):
    """Camera-to-world rotation, camera centre (m) and reprojection RMS from the floor video."""

    detector = make_detector(board)
    best = None
    size = None
    for index, frame in sample_frames(path, samples):
        size = (frame.shape[1], frame.shape[0])
        found = detect(board, frame, detector)
        if progress:
            progress("floor %s: frame %d" % (Path(path).name, index))
        if found is None:
            continue
        obj, img = found
        # a flat board can fit two mirrored poses: refine both, keep the one that reprojects best
        count, rvecs, tvecs, _errors = cv2.solvePnPGeneric(obj, img, lens.matrix, _dist5(lens.dist),
                                                           flags=cv2.SOLVEPNP_IPPE)
        if not count:
            continue
        candidates = []
        for rvec, tvec in zip(rvecs, tvecs):
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, lens.matrix, _dist5(lens.dist), rvec, tvec)
            projected, _ = cv2.projectPoints(obj, rvec, tvec, lens.matrix, _dist5(lens.dist))
            candidates.append((float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1)))),
                               rvec, tvec))
        rms, rvec, tvec = min(candidates, key=lambda c: c[0])
        key = (len(obj), -rms)
        if best is None or key > best[0]:
            best = (key, rvec, tvec, rms)
    if size is None:
        raise CalibrationError("%s has no readable frames" % Path(path).name)
    if tuple(size) != tuple(lens.size):
        raise CalibrationError("%s is %dx%d but the lens was measured at %dx%d; use the same camera settings"
                               % (Path(path).name, size[0], size[1], lens.size[0], lens.size[1]))
    if best is None:
        raise CalibrationError("%s: the floor board was not found. Every camera must see the whole board."
                               % Path(path).name)
    _key, rvec, tvec, rms = best
    rotation_cb, _ = cv2.Rodrigues(rvec)
    centre_b = -rotation_cb.T @ tvec.ravel()
    board_centre = np.array([board.size_m[0] / 2.0, board.size_m[1] / 2.0, 0.0])
    rotation_wc = _BOARD_TO_WORLD @ rotation_cb.T
    position = _BOARD_TO_WORLD @ (centre_b - board_centre)
    if position[2] <= 0:
        raise CalibrationError("%s: the camera comes out below the floor. Lay the board face up." % Path(path).name)
    return rotation_wc, position, rms


def calibrate_camera(name: str, board: Board, floor_video: str | Path, *, lens_video: str | Path = "",
                     focal_mm: float = 0.0, sensor_width_mm: float = 0.0, progress: Progress = None) -> CameraResult:
    if not str(floor_video or "").strip():
        raise CalibrationError("%s: choose its floor video" % name)
    if str(lens_video or "").strip():
        lens = lens_from_video(lens_video, board, progress=progress)
    else:
        lens = lens_from_values(focal_mm, sensor_width_mm, video_size(floor_video))
    rotation, position, rms = floor_pose(floor_video, board, lens, progress=progress)
    result = CameraResult(name, lens, rotation, position, rms, distortion_px(lens))
    if lens.coverage() < 1.0:
        result.notes.append("the lens video did not reach every image corner: film the board near all four corners")
    if lens.rms_px is not None and lens.rms_px > 1.0:
        result.notes.append("lens error %.2f px is high: refilm the lens video slower and sharper" % lens.rms_px)
    if rms > 2.0:
        result.notes.append("floor error %.2f px is high: check the board size and that it lies flat" % rms)
    if result.distorted:
        result.notes.append("lens distortion %.1f px: undistort this camera's videos" % result.distortion_px)
    return result


# -- YAML --------------------------------------------------------------------

def quaternion_wxyz(rotation: np.ndarray) -> list:
    """Hamilton ``[w, x, y, z]`` of a rotation matrix, ``w >= 0``."""

    m = np.asarray(rotation, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q) / np.linalg.norm(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def rotation_from_wxyz(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _numbers(values) -> str:
    return "[%s]" % ", ".join(repr(float(v)) for v in values)


def yaml_text(results: Sequence[CameraResult]) -> str:
    lines = ["# MAMMA calibration (pinhole + radtan). World: Z up, floor z=0, metres.",
             "# Made by MAMMA_Calibration from ChArUco board videos.", "cameras:"]
    for r in results:
        check_camera_name(r.name)
        k = r.lens.matrix
        lines += [
            "  %s:" % r.name,
            "    camera_model: pinhole",
            "    distortion_model: radtan",
            "    intrinsics: %s" % _numbers([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]),
            "    distortion_coeffs: [0.0, 0.0, 0.0, 0.0]",
            "    resolution: [%d, %d]" % tuple(int(v) for v in r.lens.size),
            "    translation: %s" % _numbers(r.position),
            "    rotation_quaternion: %s" % _numbers(quaternion_wxyz(r.rotation)),
        ]
    return "\n".join(lines) + "\n"


def write_yaml(path: str | Path, results: Sequence[CameraResult]) -> Path:
    if not results:
        raise CalibrationError("no cameras to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(yaml_text(results), encoding="utf-8")
    part.replace(path)
    return path


def check_camera_name(name: str) -> str:
    """Camera names are video file stems and plain YAML keys."""

    if not name or name != name.strip() or any(c in name for c in ':#/\\"\'[]{},&*!|>%@`') \
            or name[0] in "-?" or any(ord(c) < 32 for c in name):
        raise CalibrationError("camera name %r cannot be a YAML key; rename the video file" % name)
    return name


def check_yaml(path: str | Path, views: Optional[dict] = None) -> list:
    """Problems with a MAMMA YAML calibration (empty list = fine).

    ``views`` maps camera name -> (width, height) of the video it must match.
    """

    import yaml

    problems = []
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return ["cannot read %s: %s" % (Path(path).name, error)]
    cameras = data.get("cameras") if isinstance(data, dict) else None
    if not isinstance(cameras, dict) or not cameras:
        return ["no 'cameras:' mapping"]
    lengths = {"intrinsics": 4, "resolution": 2, "translation": 3, "rotation_quaternion": 4}
    for name, cam in cameras.items():
        if not isinstance(cam, dict):
            problems.append("%s: not a mapping" % name)
            continue
        if cam.get("camera_model") != "pinhole":
            problems.append("%s: camera_model must be pinhole" % name)
        model = cam.get("distortion_model")
        coeffs = cam.get("distortion_coeffs")
        want = {"radtan": 4, "vicon_radial_2": 5}.get(model)
        if want is None:
            problems.append("%s: distortion_model must be radtan or vicon_radial_2" % name)
        elif not _is_numbers(coeffs, want):
            problems.append("%s: distortion_coeffs needs %d numbers for %s" % (name, want, model))
        elif model == "radtan" and any(float(v) for v in coeffs):
            problems.append("%s: non-zero distortion; MAMMA fits a pinhole model, undistort the videos" % name)
        for key, n in lengths.items():
            if not _is_numbers(cam.get(key), n):
                problems.append("%s: %s needs %d numbers" % (name, key, n))
        if _is_numbers(cam.get("rotation_quaternion"), 4) and \
                abs(np.linalg.norm(np.array(cam["rotation_quaternion"], dtype=float)) - 1) > 1e-3:
            problems.append("%s: rotation_quaternion is not unit length" % name)
        if _is_numbers(cam.get("translation"), 3) and float(cam["translation"][2]) <= 0:
            problems.append("%s: camera is at or below the floor (z <= 0); the world must be Z up" % name)
    for name, size in (views or {}).items():
        cam = cameras.get(name)
        if cam is None:
            problems.append("%s: no camera of that name in the file" % name)
        elif _is_numbers(cam.get("resolution"), 2) and tuple(int(v) for v in cam["resolution"]) != tuple(size):
            problems.append("%s: resolution %s but the video is %dx%d" % (name, cam["resolution"], *size))
    return problems


def _is_numbers(value, n) -> bool:
    return isinstance(value, list) and len(value) == n and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)


# -- undistort ---------------------------------------------------------------

def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # optional
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def undistort_video(src: str | Path, dst: str | Path, lens: Lens, progress: Progress = None) -> Path:
    """Write ``src`` with the lens distortion removed; the camera matrix is kept as is.

    Same size, fps and frame count; audio copied. H.264 CRF 16 through ffmpeg when
    available, else OpenCV's mp4v without audio. Written to ``.part`` then renamed.
    """

    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.stem + ".part" + dst.suffix)
    w, h = video_size(src)
    capture = _open(src)
    if (w, h) != tuple(lens.size):
        capture.release()
        raise CalibrationError("%s is %dx%d but its lens was measured at %dx%d" % (src.name, w, h, *lens.size))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    map_x, map_y = cv2.initUndistortRectifyMap(lens.matrix, _dist5(lens.dist), None, lens.matrix, (w, h), cv2.CV_32FC1)
    ffmpeg = find_ffmpeg()
    process = writer = log = None
    try:
        if ffmpeg:
            command = [ffmpeg, "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                       "-s", "%dx%d" % (w, h), "-r", repr(float(fps)), "-i", "-", "-i", str(src),
                       "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                       "-pix_fmt", "yuv420p", "-c:a", "copy", str(part)]
            log = tempfile.TemporaryFile()  # not a pipe: a chatty ffmpeg must never block us
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        else:
            writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            fixed = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if process:
                try:
                    process.stdin.write(fixed.tobytes())
                except BrokenPipeError:
                    process.wait()
                    raise CalibrationError("ffmpeg stopped on %s: %s" % (src.name, _tail(log)))
            else:
                writer.write(fixed)
            index += 1
            if progress and index % 30 == 0:
                progress("undistort %s: %d/%s" % (src.name, index, total or "?"))
        if process:
            process.stdin.close()
            if process.wait() != 0:
                raise CalibrationError("ffmpeg failed on %s: %s" % (src.name, _tail(log)))
        if index == 0:
            raise CalibrationError("%s has no readable frames" % src.name)
    except BaseException:
        if process and process.poll() is None:
            process.kill()
        part.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if log is not None:
            log.close()
    part.replace(dst)
    return dst


def _tail(log) -> str:
    log.seek(0)
    return log.read().decode("utf-8", "replace").strip()[-400:]


def match_videos(folder: str | Path, names: Sequence[str]) -> dict:
    """Camera name -> the video in ``folder`` with that file name (case-insensitive)."""

    by_stem = {}
    for path in sorted(Path(folder).iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            by_stem.setdefault(path.stem.lower(), str(path))
    return {name: by_stem[name.lower()] for name in names if name.lower() in by_stem}


def undistorted_path(view: str | Path, camera: str) -> Path:
    """``<view folder>/undistorted/<camera>.mp4`` (the camera name stays the file stem)."""

    return Path(view).parent / "undistorted" / (camera + ".mp4")


# -- result file for hosts (Tnuah) ----------------------------------------------

def write_result(path: str | Path, yaml_path: str = "", views: Optional[dict] = None) -> None:
    """``{"calibration": yaml, "views": {camera: undistorted video}}`` for the app that launched us."""

    Path(path).write_text(json.dumps({"calibration": str(yaml_path), "views": views or {}}, indent=2),
                          encoding="utf-8")
