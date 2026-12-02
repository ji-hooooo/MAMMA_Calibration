# SPDX-License-Identifier: Apache-2.0
"""Check the tool against a known rig: render board videos through its cameras, calibrate, compare.

    python scripts/simulate_rig.py truth.yaml out_dir [--scale 0.5] [--k1 -0.08] [--squares 6 4 90 67]

``truth.yaml`` is any MAMMA calibration (Z up, floor z = 0) used as ground truth. For every
camera this writes a lens video (board held so it fills about half the frame width, moved over the whole frame) and
a floor video (board lying flat where the cameras look), with blur, noise, mp4 compression and the
given radial distortion, then runs the same calibration as the window and prints the errors.
``--scale`` shrinks the cameras (0.5 = 4K -> 1080p) to see what lower resolutions do.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mamma_calibration import core  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0])  # board frame <-> world (same as core)
rng = np.random.default_rng(7)


def render(board, image, size, k, dist, r_cb, t, ppm):
    """The board as camera (k, dist) sees it with board->camera pose (r_cb, t)."""

    w, h = size
    hom = k @ np.column_stack([r_cb[:, 0], r_cb[:, 1], t]) @ np.diag([1 / ppm, 1 / ppm, 1])
    frame = cv2.warpPerspective(image, hom, size, flags=cv2.INTER_AREA, borderValue=150)
    if np.any(dist):
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        src = cv2.undistortPoints(np.stack([xs, ys], -1).reshape(-1, 1, 2), k, np.append(dist, 0.0), P=k)
        src = src.reshape(h, w, 2)
        frame = cv2.remap(frame, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderValue=150)
    frame = cv2.GaussianBlur(frame, (0, 0), 0.8)
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def write(path, frames, size):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for frame in frames:
        writer.write(frame)
    writer.release()


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("truth")
    parser.add_argument("out")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--k1", type=float, default=-0.08, help="radial distortion of every camera")
    parser.add_argument("--squares", type=float, nargs=4, default=(6, 4, 90, 67),
                        metavar=("X", "Y", "SQUARE_MM", "MARKER_MM"))
    args = parser.parse_args(argv)
    board = core.Board(int(args.squares[0]), int(args.squares[1]), args.squares[2] / 1000, args.squares[3] / 1000)
    ppm = 2500.0
    image = board.cv().generateImage(tuple(int(v * ppm) for v in board.size_m), marginSize=0, borderBits=1)
    centre = np.array([board.size_m[0] / 2, board.size_m[1] / 2, 0.0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = yaml.safe_load(Path(args.truth).read_text())["cameras"]
    # the board lies where the optical axes meet the floor (mean of the hits); the tool's world
    # is centred on the board, so the truth is shifted by that point for the comparison
    hits = []
    for cam in cams.values():
        axis = core.rotation_from_wxyz(cam["rotation_quaternion"])[:, 2]
        origin = np.array(cam["translation"], dtype=float)
        if axis[2] < -1e-3:
            hits.append(origin - axis * origin[2] / axis[2])
    spot = np.mean(hits, axis=0) if hits else np.zeros(3)
    spot[2] = 0.0
    print("board on the floor at (%.2f, %.2f) m" % (spot[0], spot[1]))
    print("%-8s %10s %9s %9s %9s %9s %8s %s" % ("camera", "size", "pos cm", "rot deg", "focal %", "floor px",
                                              "dist px", "notes"))
    for name, cam in cams.items():
        size = tuple(int(round(v * args.scale)) for v in cam["resolution"])
        fx, fy, cx, cy = (v * args.scale for v in cam["intrinsics"])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        dist = np.array([args.k1, 0.0, 0.0, 0.0])
        r_wc = core.rotation_from_wxyz(cam["rotation_quaternion"])
        position = np.array(cam["translation"], dtype=float) - spot
        # floor: board at the world origin, face up
        r_cw = r_wc.T
        floor = [render(board, image, size, k, dist, r_cw @ FLIP, -r_cw @ (FLIP @ centre + position), ppm)] * 3
        write(out / ("floor_%s.mp4" % name), floor, size)
        # lens: board about half the frame wide, tilted, over a 3x3 grid of the frame (corners included)
        near = board.size_m[0] * fx / (0.5 * size[0])
        lens = []
        for gy in (-1, 0, 1):
            for gx in (-1, 0, 1):
                depth = near * rng.uniform(0.85, 1.2)
                bw = 0.5 * size[0]  # board width in px; keep it inside the frame, touching the edges
                bh = bw * board.size_m[1] / board.size_m[0]
                ox, oy = 0.45 * (size[0] - bw), 0.45 * max(size[1] - bh, 0.0)
                aim = np.array([gx * ox / fx * depth, gy * oy / fy * depth, depth])
                for tilt in ((0.35, 0.0), (-0.3, 0.3)):
                    r, _ = cv2.Rodrigues(np.array([tilt[0], tilt[1], rng.uniform(-0.2, 0.2)]))
                    lens.append(render(board, image, size, k, dist, r, aim - r @ centre, ppm))
        write(out / ("lens_%s.mp4" % name), lens, size)
        try:
            result = core.calibrate_camera(name, board, out / ("floor_%s.mp4" % name),
                                           lens_video=out / ("lens_%s.mp4" % name))
        except core.CalibrationError as error:
            print("%-8s %10s FAILED: %s" % (name, "%dx%d" % size, error))
            continue
        print("%-8s %10s %9.1f %9.2f %9.2f %9.2f %8.1f %s" % (
            name, "%dx%d" % size, np.linalg.norm(result.position - position) * 100,
            angle_deg(result.rotation, r_wc), (result.lens.matrix[0, 0] / fx - 1) * 100,
            result.floor_rms_px, result.distortion_px, "; ".join(result.notes)))


if __name__ == "__main__":
    main()
