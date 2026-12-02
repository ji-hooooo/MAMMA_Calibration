# MAMMA_Calibration

Make the camera calibration file for [MAMMA](https://github.com/cuevhv/mamma) multi-view motion
capture from a few videos of a printed ChArUco board. Windows, macOS and Linux.

> Unofficial. Not affiliated with or endorsed by the MAMMA authors. It writes the YAML layout
> MAMMA reads (`capture/loaders/yaml_loader.py`); see [YOUR-DATA.md](https://github.com/cuevhv/mamma/blob/main/docs/YOUR-DATA.md).

MAMMA does not calibrate cameras itself: it needs, for every camera, how the lens sees
(focal length, image centre) and where the camera stands and looks. This tool measures both.

## Install

- **App**: download the archive for your system from
  [Releases](../../releases), unpack, run `MAMMA_Calibration` (macOS: right-click → Open the first
  time, the app is not signed).
- **Python 3.10+**: `pip install git+https://github.com/ji-hooooo/MAMMA_Calibration` then run `mamma-calibration`.

Optional: [ffmpeg](https://ffmpeg.org/) on `PATH` for *Undistort Views* (H.264 + audio). Without it
the corrected videos are written as mp4v without audio.

## What to film

You need one board and, per camera, one or two short videos. Keep each camera's zoom, focus
and resolution the same as for the real capture, and do not move the cameras afterwards.

1. **Print the board.** *Save for Printing…* with the default preset, **A2 from 4 × A4 sheets**
   (6 × 4 squares of 90 mm, markers 67 mm = 540 × 360 mm), writes a 4-page PDF. Print it at 100 % /
   actual size (no "fit to page") and check the 100 mm bar on each sheet with a ruler. Cut each sheet
   along the grey line next to *CUT*, butt the sheets edge to edge in the printed order (A1 A2 / B1 B2),
   tape them on the back and fix them to something flat and rigid. The cuts fall on square edges, so no
   marker is split. A3 / Letter sheets and a single true-size PNG (for a large-format printer) work too.
   Then measure one square with a ruler and enter the real size.
   Bigger rooms need a bigger board (raise *Square size*): as a rule of thumb the markers should be
   40–50 px wide in the floor video (about A2 for 4K cameras at 3–4 m, A0 for 1080p).
2. **Lens video** (per camera, ~20 s). Hold the board up and move it slowly through the whole
   picture — centre, edges and **all four corners** — tilting it different ways. Sharp, not blurred.
   If you know the lens instead, set *Lens* to *Values* and enter the focal length and sensor width
   in mm (assumes no lens distortion).
3. **Floor video** (all cameras, a few seconds). Lay the board flat, face up, in the middle of the
   capture area so every camera sees all of it. One recording from all cameras is enough.

## Use

1. *Add Capture Videos…* — the videos you will give MAMMA, one per camera. Their file names
   (without extension) are the camera names, as in MAMMA. Or *Add Camera* and type the names.
2. Set each camera's lens video (or values) and floor video: double-click a cell, or use
   *Lens/Floor Videos Folder…* to match files by camera name.
3. *Calculate* writes the YAML and shows, per camera: lens error and floor error (reprojection,
   pixels — under 1 px is good), camera height, lens distortion.
4. *Check YAML…* validates any MAMMA YAML (and, with capture videos added, names and resolutions).

**Result world**: origin at the floor board's centre, board surface z = 0, Z up, +X along the
board's *Squares X* edge, metres. Cameras are written camera-to-world with Hamilton `[w, x, y, z]`
quaternions in the OpenCV camera frame (+X right, +Y down, +Z forward).

### Lens distortion

MAMMA fits a pinhole camera, so the YAML always carries zero distortion. A lens is treated as
distorted only if distortion fits the board clearly better (>10 %) than a plain pinhole; phones
usually straighten their own video. If a measured lens moves points by more than 1.5 px, the tool warns. Press **Undistort Views** to write corrected
copies of the capture videos to `<video folder>/undistorted/<camera>.mp4` (same size, fps, frames
and audio) and give those to MAMMA. Nothing is rewritten unless you press it.

## For host applications

```
mamma-calibration --camera cam_01=/take/videos/cam_01.mp4 --camera cam_02=/take/videos/cam_02.mp4 \
                  --output /take/calibration.yaml --result /tmp/result.json
```

When the window closes, `--result` holds
`{"calibration": "<saved yaml or empty>", "views": {"<camera>": "<undistorted video>"}}`.

## Check it against a known rig

```
python scripts/simulate_rig.py some_mamma_calibration.yaml /tmp/sim [--scale 0.5] [--k1 -0.08] [--squares 6 4 90 67]
```

Renders lens and floor board videos through the cameras of any MAMMA YAML (blur, noise, mp4
compression, lens distortion), calibrates them like the window does and prints position (cm),
rotation (deg) and focal (%) errors against that YAML. With a 4-iPhone 4K rig (1.6 m high,
~4 m away) and the A2 preset: 0.2–1.2 cm, under 0.15 deg, under 0.1 % focal. At 1080p the same
rig needs a larger floor board.

## Develop

```
python -m venv .venv && .venv/bin/pip install -e ".[test]" && .venv/bin/pytest
```

Tests render the board through known virtual cameras and check the tool recovers them.
Pushing a `v*` tag builds the Windows/macOS/Linux apps with PyInstaller and attaches them to a release.

## License

Apache-2.0 (see `LICENSE`, `NOTICE`). Release builds include OpenCV (Apache-2.0), NumPy (BSD),
PyYAML (MIT) and PySide6/Qt (LGPL-3.0).
