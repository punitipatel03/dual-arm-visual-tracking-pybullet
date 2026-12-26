# Visual-Guided Dual-Arm Synchronization with Decentralized Control

PyBullet simulation for the CynLr *Robotics Simulation Design Problem*.

* **Robot A**: a 6-DoF UR5-style arm with a parallel gripper. It picks up a marker cube, carries it into the shared zone and runs the motion patterns in order: a circle, then a Lissajous (∞) figure-eight, both flat in a vertical plane, then a sine wave perpendicular to the plane: the cube moves in and out through the plane while sweeping from top to bottom.
* **Robot B**: a 7-DoF Franka Panda with a camera on its tip. It tracks the cube using **only its own camera images** and its own joint encoders, and holds a fixed relative pose to it: 0.40 m stand-off, object centred in the image.

Both arms are blue and white on white tables, styled after Figure 1 of the problem statement.

```
dual_arm_sync/
├── run_simulation.py        entry point (main loop, CLI)
├── requirements.txt
├── dualarm/
│   ├── config.py            all parameters, frames, units, rates, presets
│   ├── urdf_builder.py      UR5+gripper URDF, Panda+tip-camera URDF (generated)
│   ├── scene.py             tables, robots, marker cube, occluder
│   ├── kinematics.py        rotations, Jacobians (world frame), DLS solver
│   ├── patterns.py          single definition of circle / figure-eight / sine + phase law
│   ├── robot_a.py           leader: plan / segment state machine / resolved-rate control
│   ├── camera.py            RGB-D tip camera + latency / drop / blackout channel
│   ├── perception.py        marker detector + constant-velocity Kalman filter
│   ├── robot_b.py           follower: state machine + 7-DoF visual servoing
│   ├── evaluation.py        ground-truth monitor (observer only) + metrics
│   ├── recorder.py          MP4 frame drawing (overview + B camera inset + HUD)
│   ├── video_parallel.py    renders the MP4 from the recorded run on all CPU cores
│   ├── gui_view.py          GUI-only drawing (plane, live traces) and camera keys
│   └── plots.py             tracking performance plots
├── docs/
│   ├── make_flowchart.py    renders docs/flowchart.png
│   ├── make_figures.py      draws the report tracking figure from the CSV logs
│   ├── make_report.py       builds docs/Technical_Report.pdf from the outputs
│   ├── flowchart.png
│   └── Technical_Report.pdf technical report (2 pages + flowchart appendix)
└── outputs/<preset>/        simulation.mp4, metrics_log.csv, summary.json, plot_*.png, replay.pkl
```

## 1. Install

Requires Python 3.9 or newer (tested with 3.13).

```bash
git clone https://github.com/punitipatel03/dual-arm-visual-tracking-pybullet.git
cd dual-arm-visual-tracking-pybullet
pip install -r requirements.txt
```

## 2. Run

```bash
python run_simulation.py                    # headless: video + CSV + JSON + plots
python run_simulation.py --gui --no-video   # simulate, then smooth real-time replay in the PyBullet window
python run_simulation.py --gui --live --no-video   # watch the simulation loop live (slower than real time)
python run_simulation.py --preset stress    # robustness test (see below)
```

**GUI camera controls** (click the 3-D view first). The window stays open after the run so you can inspect the traces; close it to exit, or pass `--close`.

| key / mouse | action |
|---|---|
| arrow keys | pan |
| `+` / `-` | zoom |
| `1` | overview (Figure 1 viewpoint) |
| `2` | face-on view of the vertical plane: circle and figure-eight undistorted |
| `3` | side view (plane edge-on): shows the sine wave crossing the plane |
| `4` | top view |
| `0` | reset |
| `f` | toggle: view follows the cube |
| Ctrl + left-drag / Ctrl + middle-drag / wheel | rotate / pan / zoom |

**Why the GUI replays.** Robot B's camera is rendered in software (about 30–50 ms per frame on a CPU, with a new frame every 33 ms), so a live window cannot keep real time and stutters. With `--gui` the window opens at once. The run is computed headless in a background process (which also writes the CSV, plots and video) and streamed to the window every second. Playback starts automatically as soon as enough is buffered to play smoothly to the end (about 30 s on a laptop CPU), at exact real time (60 fps).

**Instant start.** Every run saves its recorded states as `outputs/<preset>/replay.pkl`, tagged with a fingerprint of the config and all simulation code. If `--gui` finds a saved run with the same fingerprint, playback starts immediately with no simulation wait; any change to the config or code triggers a fresh simulation. `--resim` forces one. Every replayed frame is a recorded physics state (joint angles of both arms and the cube pose), so nothing is interpolated. `--live` shows the loop live instead.

In the GUI everything is drawn from the simulation state, nothing is pre-scripted:
* **red / orange / magenta**: the cube's actual 3-D path. The circle (red) and figure-eight (orange) lie flat on the plane; the sine (magenta) crosses the plane ±4 cm while sweeping top to bottom (press `3` to see it edge-on).
* **grey**: the same path projected onto the plane, giving the pure circle and figure-eight flat on the green grid.
* **dark blue**: the actual path of Robot B's tip camera.
* **yellow**: a live line from Robot B's camera to where Robot B *estimates* the cube is, from its own detection and Kalman filter.
* `--show-ideal` also draws the commanded ideal patterns in light blue.

Debug lines are never rendered into Robot B's camera images, so they cannot influence it.

Options: `--latency-ms 80`, `--dropout 0.2`, `--occluder`, `--abrupt`, `--out DIR`, `--no-plots`, `--fast` (live GUI without real-time pacing).

A headless run takes about 4 minutes on a 6-core laptop: about 1 minute of simulation, then the 960×540 video is rendered in software from the recorded run, split across all CPU cores. Add `--no-video` to skip the video.

The `stress` preset combines all of these:
* 100 ms camera latency
* 15 % random frame loss
* a 0.6 s camera blackout as the circle ends (lead-out, t = 25.0–25.6 s)
* a visual occluder bar in the line of sight
* abrupt (constant-speed) pattern switching, which creates velocity discontinuities

## 3. Architecture

![flowchart](docs/flowchart.png)

### Frames, units and rates
* World frame: z up, metres, radians, seconds. +x points from table A to table B. The motion plane is x = x0, and the hold point is C = (x0, y0, z0) = (−0.15, 0, 1.10).
* Camera optical frame (OpenCV convention): x right, y down, z forward. Pixels (u, v) start at the top-left.
* The physics engine and both joint-space controllers run at **240 Hz**. The camera runs at **30 Hz** (320×240, 58° vertical FOV, RGB-D). Default latency from capture to controller is **33 ms**.

### Robot A: leader (`robot_a.py`)
Robot A runs a time-indexed segment state machine:

`HOME → APPROACH → DESCEND → GRASP → LIFT → TRANSFER → HOLD → CIRCLE_LEADIN → CIRCLE → CIRCLE_LEADOUT → LISSAJOUS → SINE_LEADIN → SINE → SINE_LEADOUT → RETURN → FINAL_HOLD → DONE`

* Each segment outputs a TCP reference pose. Positions use min-jerk interpolation and orientations use slerp; during TRANSFER the gripper turns from pointing down to pointing at Robot B.
* Motion patterns, with θ(t) at constant angular speed plus a 1.2 s raised-cosine speed ramp at each end, so every pattern starts and ends at C with zero velocity:
  * circle: `y = r cos θ`, `z = r sin θ`
  * figure-eight: `y = a sin θ`, `z = b sin 2θ`
  * then, right after the curves, a sine wave perpendicular to the plane: `x = A sin(3θ)`, `z = L − 2Lθ/2π` (A = 4 cm, L = 12 cm, 3 waves, 8 s). x and z share θ, so the path is an exact spatial sine.
  * `--set motion.perp_mode=blended` instead superimposes the sine on both curves
* Tracking uses resolved-rate control at 240 Hz: `q̇ = J#(v_ff + Kp·e)`, with a damped least-squares inverse, velocity scaling and joint clamps.
* Grasping: the fingers close, contact is confirmed on both fingers, and the cube is then attached with a fixed constraint so the grasp stays stable.

### Robot B: decentralized follower (`robot_b.py`, `perception.py`)
`RobotB` receives only its own body id and its camera. `update()` receives only camera frames. Robot A's joints, the object id and ground-truth poses are never passed in.

1. **Detect**: HSV threshold for the orange cube, take the largest blob and fill the marker holes. This gives a centroid (u, v) and a median depth. The point is back-projected, then the distance from the visible face to the cube centre is added (the cube size is known). Finally it is moved into the world frame using the camera pose stamped at capture time from **B's own forward kinematics**.
2. **Estimate**: a constant-velocity Kalman filter updates at `t_capture`, rejecting measurements outside a gate. It then **predicts forward to `t_now`**, which compensates for the latency.
3. **Relative-pose goal**:
   * position `p_des = p_obj + d·b`, where `b` points from the object back toward B's base and `d = 0.40 m`
   * orientation `R_des = look-at(p_obj − p_cam)`, which keeps the object centred while the position converges
   * clamps to B's workspace box and a minimum stand-off
4. **7-DoF joint-space control at 240 Hz**:
   * `q̇ = J#[v; ω] + (I − J#J)·q̇₀`, with `v = v_obj + Kp·e_p` (feed-forward) and `ω = Ko·log(R_des Rᵀ)`
   * `q̇₀` attracts the arm toward its home posture and repels joints from their limits, which resolves the redundancy
   * damping adapts to manipulability; velocities are scaled uniformly; soft limits sit 0.05 rad inside the hard limits
5. **State machine**:
   * **WAIT** (parked) → **TRACK** after 3 consecutive detections within the 0.8 m tracking range
   * TRACK → **COAST** after 0.35 s without detections (continues on the prediction, with its velocity decaying)
   * COAST → **HOLD** after 1.5 s lost; HOLD returns to TRACK once the cube is reacquired
   * TRACK → **FROZEN** when the object has stopped for 3 s after moving; B holds its last safe pose

At t = 0 the cube is about 1.1 m from B's camera, outside the tracking range, so B stays parked. B acquires the cube during Robot A's transfer.

### Evaluation (`evaluation.py`)
The ground-truth monitor is an **observer only**: it reads true poses for logging and metrics and never feeds them back. Every physics step it logs a CSV row (`outputs/<preset>/metrics_log.csv`) with:

| metric | definition |
|---|---|
| frame retention % | detected frames ÷ frames captured while tracking / during motion |
| 2-D centering error | true object centre projected into B's camera, distance to image centre (px, and normalised by half the image diagonal) |
| depth error | true depth along the optical axis minus 0.40 m |
| pointing error | angle between the optical axis and the line of sight |
| tracking lag | time shift that best aligns the camera's path with the object's path in the plane (minimum RMS, sub-sample) |
| joint limits | control steps within 0.5° of a hard limit (hits) and beyond it (violations), for A and B, plus B's soft-limit clamps |
| clearances | minimum distance arm–arm (including the held cube vs B) and arm–table (moving links), sampled at 30 Hz |

## 4. Verifying each stage

Run with `--gui`, or watch `outputs/nominal/simulation.mp4`. The console prints every state change:

| stage | what you should see | console |
|---|---|---|
| Home pose | both arms parked facing the gap; cube on A's table, out of B's range | `Robot A: HOME  Robot B: WAIT` |
| Grasp / entry | A picks the cube top-down and carries it, gripper turning toward B; B switches to tracking mid-transfer | `TRANSFER ... Robot B: TRACK` |
| 1-cycle tracking | one flat circle, one flat figure-eight, then the sine wave across the plane; B's camera moves with it (inset shows the cube centred) | `CIRCLE`, `LISSAJOUS`, `SINE` |
| Finish / freeze | A ramps back to C and holds; B settles and freezes | `FINAL_HOLD ... Robot B: FROZEN` |
| Log output | finish summary printed; files in `outputs/<preset>/` | `FINISH SUMMARY` |

## 5. Outputs
* `simulation.mp4`: overview video with the reference plane, the object path, Robot B's camera inset and a status display
* `metrics_log.csv`: per-step log at 240 Hz (~13 k rows)
* `summary.json`: the finish metrics
* `plot_paths.png`, `plot_axes.png`, `plot_errors.png`, `plot_joints_clearance.png`, `plot_pattern_check.png` (Robot A's measured path vs the exact pattern formulas)
* `replay.pkl`: recorded states of the run, used by `--gui` for an instant smooth replay

To rebuild the report after new runs (needs `reportlab`, plus `pymupdf` only if you want to preview pages):

```bash
python run_simulation.py                     # nominal
python run_simulation.py --preset stress     # stress
python docs/make_flowchart.py
python docs/make_report.py                   # -> docs/Technical_Report.pdf
```
