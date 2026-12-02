# SPDX-License-Identifier: Apache-2.0
"""Synthetic ChArUco renders with known cameras -> the tool must recover them."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from mamma_calibration import core

BOARD = core.Board()
SIZE = (1280, 720)
K = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1]])
PPM = 3000.0  # board render px per metre
F = np.diag([1.0, -1.0, -1.0])
CENTRE = np.array([BOARD.size_m[0] / 2, BOARD.size_m[1] / 2, 0.0])
_BOARD_PX = BOARD.cv().generateImage(tuple(int(v * PPM) for v in BOARD.size_m), marginSize=0, borderBits=1)


def render(r_cb, t, dist=None):
    """The board seen by a camera with board->camera rotation ``r_cb`` and translation ``t``."""

    h = K @ np.column_stack([r_cb[:, 0], r_cb[:, 1], t]) @ np.diag([1 / PPM, 1 / PPM, 1])
    image = cv2.warpPerspective(_BOARD_PX, h, SIZE, flags=cv2.INTER_AREA, borderValue=128)
    if dist is not None:  # output pixel (distorted) -> where it sits in the pinhole render
        xs, ys = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
        grid = np.stack([xs, ys], -1).reshape(-1, 1, 2)
        src = cv2.undistortPoints(grid, K, np.append(dist, 0.0), P=K).reshape(SIZE[1], SIZE[0], 2)
        image = cv2.remap(image, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderValue=128)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def write_video(path, frames, fps=30.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, SIZE)
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def look_at(position, target=(0, 0, 0)):
    z = np.asarray(target, float) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])  # camera-to-world


def floor_frames(position, dist=None, count=6):
    r_wc = look_at(np.asarray(position, float))
    r_cw = r_wc.T
    r_cb = r_cw @ F
    t = r_cw @ (-F @ CENTRE - np.asarray(position, float))
    return [render(r_cb, t, dist)] * count, r_wc


def lens_frames(dist=None):
    frames = []
    for ax in (-0.5, 0.0, 0.5):
        for ay in (-0.4, 0.0, 0.4):
            for cx, cy in ((-0.12, -0.06), (0.12, 0.06)):
                r, _ = cv2.Rodrigues(np.array([ax, ay, 0.1]))
                t = np.array([cx, cy, 1.0]) - r @ CENTRE
                frames.append(render(r, t, dist))
    return frames


def test_values_lens_and_floor_pose_round_trip_through_yaml(tmp_path):
    results, truth = [], {}
    for name, position in (("cam_01", (1.6, -1.2, 1.3)), ("cam_02", (-1.4, 1.0, 1.7))):
        frames, r_wc = floor_frames(position)
        video = write_video(tmp_path / (name + ".avi"), frames)
        focal_mm, sensor_mm = 900.0 * 36.0 / SIZE[0], 36.0  # = fx 900 px
        result = core.calibrate_camera(name, BOARD, video, focal_mm=focal_mm, sensor_width_mm=sensor_mm)
        assert np.allclose(result.lens.matrix, K)
        assert np.allclose(result.position, position, atol=0.01)
        assert np.allclose(result.rotation, r_wc, atol=0.01)
        assert result.floor_rms_px < 1.0 and not result.distorted
        results.append(result)
        truth[name] = (position, r_wc)
    path = core.write_yaml(tmp_path / "calibration.yaml", results)
    assert core.check_yaml(path, {"cam_01": SIZE, "cam_02": SIZE}) == []
    cams = yaml.safe_load(path.read_text())["cameras"]
    for name, (position, r_wc) in truth.items():
        assert np.allclose(cams[name]["translation"], position, atol=0.01)
        assert np.allclose(core.rotation_from_wxyz(cams[name]["rotation_quaternion"]), r_wc, atol=0.01)
        assert cams[name]["distortion_coeffs"] == [0.0, 0.0, 0.0, 0.0]


def test_lens_from_video_measures_focal_and_distortion(tmp_path):
    dist = np.array([-0.12, 0.05, 0.0, 0.0])
    video = write_video(tmp_path / "lens.avi", lens_frames(dist))
    lens = core.lens_from_video(video, BOARD)
    assert lens.size == SIZE and lens.views >= core.MIN_LENS_VIEWS
    assert abs(lens.matrix[0, 0] - 900) < 9 and abs(lens.matrix[1, 1] - 900) < 9
    assert abs(lens.dist[0] - dist[0]) < 0.03
    assert core.distortion_px(lens) > core.DISTORTION_WARN_PX
    # a pinhole lens measures as undistorted
    clean = core.lens_from_video(write_video(tmp_path / "clean.avi", lens_frames()), BOARD)
    assert core.distortion_px(clean) < core.DISTORTION_WARN_PX


def test_floor_video_must_match_lens_resolution(tmp_path):
    frames, _ = floor_frames((1.6, -1.2, 1.3))
    video = write_video(tmp_path / "floor.avi", frames)
    lens = core.lens_from_values(25.0, 36.0, (1920, 1080))
    with pytest.raises(core.CalibrationError, match="same camera settings"):
        core.floor_pose(video, BOARD, lens)


def test_floor_without_board_is_an_error(tmp_path):
    blank = np.full((SIZE[1], SIZE[0], 3), 128, np.uint8)
    video = write_video(tmp_path / "floor.avi", [blank] * 4)
    with pytest.raises(core.CalibrationError, match="not found"):
        core.calibrate_camera("cam", BOARD, video, focal_mm=25, sensor_width_mm=36)


def test_undistort_keeps_size_and_frames_and_straightens(tmp_path):
    dist = np.array([-0.12, 0.05, 0.0, 0.0])
    frames, _ = floor_frames((1.6, -1.2, 1.3), dist, count=5)
    src = write_video(tmp_path / "cam_01.avi", frames)
    lens = core.Lens(SIZE, K.copy(), dist)
    out = core.undistort_video(src, core.undistorted_path(src, "cam_01"), lens)
    assert out == tmp_path / "undistorted" / "cam_01.mp4" and out.exists()
    assert not list(out.parent.glob("*.part*"))
    capture = cv2.VideoCapture(str(out))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape[:2] == (SIZE[1], SIZE[0]) and count == 5
    # the undistorted video fits the pinhole camera that the YAML describes
    obj, img = core.detect(BOARD, frame)
    pinhole = core.Lens(SIZE, K.copy(), np.zeros(4))
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    assert np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1))) < 1.0
    assert core.distortion_px(pinhole) == 0.0


def test_check_yaml_reports_problems(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"cameras": {"cam_01": {
        "camera_model": "pinhole", "distortion_model": "radtan", "intrinsics": [1, 1, 1, 1],
        "distortion_coeffs": [0, 0, 0, 0, 0], "resolution": [100, 50], "translation": [0, 0, -1],
        "rotation_quaternion": [1, 0, 0, 0]}}}))
    problems = "\n".join(core.check_yaml(path, {"cam_01": (200, 100), "cam_02": (200, 100)}))
    assert "4 numbers for radtan" in problems
    assert "below the floor" in problems
    assert "resolution" in problems
    assert "cam_02: no camera" in problems


def test_board_image_is_true_size_with_dpi(tmp_path):
    path = core.save_board_image(BOARD, tmp_path / "board.png", dpi=300)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    width_mm = image.shape[1] / 300 * 25.4
    assert abs(width_mm - (BOARD.size_m[0] * 1000 + 20)) < 1
    assert b"pHYs" in path.read_bytes()[:80]
    assert core.detect(BOARD, cv2.resize(image, None, fx=0.3, fy=0.3)) is not None


@pytest.mark.parametrize("name", ["cam:1", "a#b", "-x", " cam", ""])
def test_bad_camera_names(name):
    with pytest.raises(core.CalibrationError):
        core.check_camera_name(name)


def test_quaternion_round_trip():
    for rvec in ([0.1, 0.2, 0.3], [3.1, 0, 0], [0, 3.1, 0.01], [0, 0, -3.1]):
        r, _ = cv2.Rodrigues(np.array(rvec))
        assert np.allclose(core.rotation_from_wxyz(core.quaternion_wxyz(r)), r, atol=1e-9)


def test_match_videos_by_camera_name(tmp_path):
    for name in ("CAM_01.MP4", "cam_02.mov", "cam_03.txt", "other.mp4"):
        (tmp_path / name).write_bytes(b"")
    found = core.match_videos(tmp_path, ["cam_01", "cam_02", "cam_03"])
    assert found == {"cam_01": str(tmp_path / "CAM_01.MP4"), "cam_02": str(tmp_path / "cam_02.mov")}


def test_command_line_cameras():
    from mamma_calibration.app import parse_args

    cameras, output, result = parse_args(["--camera", "a=/x/a.mp4", "--views", "/y/cam_02.mov", "--output", "o.yaml"])
    assert cameras == [("a", "/x/a.mp4"), ("cam_02", "/y/cam_02.mov")] and output == "o.yaml" and result == ""


def test_a2_from_four_a4_sheets_cuts_on_square_edges_and_reassembles(tmp_path):
    board = core.Board(6, 4, 0.090, 0.067)
    page_mm, cols, rows = core.tile_plan(board, "A4")
    assert page_mm == (297.0, 210.0) and cols == [(0, 3), (3, 6)] and rows == [(0, 2), (2, 4)]
    pages = core.board_pages(board, "A4", dpi=150)
    assert [name for name, _p, _a in pages] == ["A1", "A2", "B1", "B2"]
    square = int(round(90 * 150 / 25.4))
    full = board.cv().generateImage((6 * square, 4 * square), marginSize=0, borderBits=1)
    stitched = np.zeros_like(full)
    for (name, page, (x, y)), (r, c) in zip(pages, [(0, 0), (0, 1), (1, 0), (1, 1)]):
        (c0, c1), (r0, r1) = cols[c], rows[r]
        h, w = (r1 - r0) * square, (c1 - c0) * square
        stitched[r0 * square:r0 * square + h, c0 * square:c0 * square + w] = page[y:y + h, x:x + w]
    assert np.array_equal(stitched, full)
    assert core.detect(board, cv2.resize(stitched, None, fx=0.4, fy=0.4)) is not None
    path = tmp_path / "board.pdf"
    assert core.save_board_pdf(board, path, "A4") == 4
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page ") == 4 and b"/MediaBox [0 0 841.8898 595.2756]" in data


def test_tile_plan_more_sheets_and_too_big():
    _page, cols, rows = core.tile_plan(core.Board(7, 5, 0.080, 0.060), "A4")
    assert len(cols) * len(rows) == 8  # portrait beats landscape (9)
    with pytest.raises(core.CalibrationError, match="does not fit"):
        core.tile_plan(core.Board(3, 3, 0.300, 0.200), "A4")
