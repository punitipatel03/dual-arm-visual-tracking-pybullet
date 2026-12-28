# Study Guide: Dual-Arm Decentralized Visual Tracking

This is a guide to how the project works, from the big picture down to the maths and the code.
Read it top to bottom once, then use the section headings to revise specific topics.

---

## 1. The project in one minute

Two robot arms face each other across a gap.

- **Robot A (the leader)** is a 6-joint UR5 arm with a gripper. It picks up an orange cube from its table,
  carries it to a centre point C in the gap, and moves it through three patterns:
  a **circle**, a **figure-eight**, and a **sine wave**.
- **Robot B (the follower)** is a 7-joint Franka Panda arm with a **camera on its tip** (no gripper).
  Its job is to keep the cube **centred in its camera image** at a distance of **0.40 m** the whole time.

**The one strict rule (decentralization):** Robot B is not allowed to know anything about Robot A or the cube
except what its own camera sees. It gets no positions, no joint angles and no plans from Robot A. The only
link between the two robots is the camera image.

**Result (normal run):** the cube stayed in view 100% of the time, with about 1 pixel of centering error,
2 ms of tracking lag and 0 joint-limit hits. In a harder "stress" run (100 ms camera delay, dropped frames,
a blocked view), it still stayed in view 100% of the time.

**Tools:** Python, PyBullet (physics simulator), NumPy, OpenCV (image processing), Matplotlib (plots).

---

## 2. The big picture (architecture)

There are three parts that run together inside one loop:

```
   ROBOT A (leader)              SIMULATED WORLD (PyBullet)            ROBOT B (follower)
 ┌────────────────────┐        ┌─────────────────────────┐        ┌──────────────────────┐
 │ 1. Plan             │        │ Physics 240 Hz          │        │ 1. See  (find cube)  │
 │ 2. Step sequence    │ joint  │ (robots, tables, cube)  │ images │ 2. Estimate (Kalman) │
 │ 3. Target path      ├───────►│                         ├───────►│ 3. State machine     │
 │ 4. Jacobian control │ cmds   │ Camera on B, 30 Hz      │ (with  │ 4. Decide target pose│
 │    + gripper        │        │ Delay / dropped frames  │ delay) │ 5. Move 7 joints     │
 └────────────────────┘        │ Monitor (measures only) │        └──────────┬───────────┘
                               └─────────────────────────┘                   │ joint cmds
                                          ▲──────────────────────────────────┘
```

Key idea: **information only flows A → world → camera → B.** B never reads anything from A.

The **monitor** in the middle can see everything (true cube position, both robots), but it only *measures*
errors for the report. It never sends anything back to either robot. That's how we prove the results honestly.

### Rates (how often things happen)

| Thing | Rate | Period |
|---|---|---|
| Physics step + both robot controllers | 240 Hz | 4.17 ms |
| Robot B camera image | 30 Hz | 33 ms (every 8th physics step) |
| Camera delay (normal / stress) | — | 33 ms / 100 ms |
| GUI replay frames | 60 Hz | 16.7 ms |

### The main loop (in `run_simulation.py`)

Every physics step (240 times a second):

```python
robot_a.update(t)                          # A follows its plan
if step % 8 == 0:                          # every 8th step = 30 Hz
    channel.push(camera.capture(t))        # B's camera takes a picture -> into the delay channel
robot_b.update(t, channel.receive(t))      # B gets only the pictures whose delay has passed
p.stepSimulation()                         # physics moves everything forward 4.17 ms
monitor.step(t)                            # measure errors (observer only)
```

Notice that `robot_b.update` receives **only camera frames**. That one line is the decentralization rule in code.

---

## 3. Coordinate frames and units

Everything uses **metres, radians, seconds**.

- **World frame:** z points up. **+x points from Robot A's table towards Robot B's table.**
- **The motion plane** is the vertical plane **x = x0** (it faces Robot B).
- **Centre point C = (x0, y0, z0) = (−0.15, 0.0, 1.10) m.**
- **Robot A base** at x = −0.70 (on table A), facing +x. **Robot B base** at x = +0.76 (on table B), facing −x.
- **Camera frame** (OpenCV convention): x right, y down, z forward (out of the lens).
  Pixel (u, v) = (column, row), origin at the top-left. Image size 320 × 240, so the centre is (160, 120).

---

## 4. The project files (what each one does)

| File | Job |
|---|---|
| `run_simulation.py` | Entry point. Builds everything, runs the main loop, saves results, runs the GUI |
| `dualarm/config.py` | All settings in one place (rates, sizes, gains, patterns, nominal vs stress) |
| `dualarm/scene.py` | Builds the world: floor, two tables, both robots, the cube, the optional blocker bar |
| `dualarm/urdf_builder.py` | Writes the robot model files: UR5 + gripper (blue/white), Panda + tip camera |
| `dualarm/kinematics.py` | Shared maths: rotations, Jacobian, DLS solver, min-jerk, look-at rotation |
| `dualarm/patterns.py` | The exact formulas for circle, figure-eight and sine (one shared definition) |
| `dualarm/robot_a.py` | Robot A: the step-by-step plan, grasping, and Jacobian control |
| `dualarm/camera.py` | Robot B's tip camera (RGB + depth) and the delay/drop channel |
| `dualarm/perception.py` | Robot B's vision: colour detection + Kalman filter |
| `dualarm/robot_b.py` | Robot B: state machine and visual servoing on all 7 joints |
| `dualarm/evaluation.py` | The monitor: measures all errors, writes CSV and summary |
| `dualarm/plots.py`, `gui_view.py`, `recorder.py`, `video_parallel.py` | Plots, GUI drawing, video |
| `docs/` | Report PDF, flowchart, and the scripts that build them |

---

## 5. Robot A: picking up and moving the cube

### 5.1 The plan (a fixed sequence of steps)

Robot A runs a **time-based sequence of segments**. Each segment says where the tool should be at each moment.

```
HOME → APPROACH → DESCEND → GRASP → LIFT → TRANSFER → HOLD
     → CIRCLE_LEADIN → CIRCLE → CIRCLE_LEADOUT
     → LISSAJOUS (figure-eight)
     → SINE_LEADIN → SINE → SINE_LEADOUT
     → RETURN → FINAL_HOLD → DONE
```

| Segment | What happens | Time |
|---|---|---|
| HOME | wait at home, gripper pointing down | 1.0 s |
| APPROACH | move 14 cm above the cube | 2.5 s |
| DESCEND | go down to the cube | 1.6 s |
| GRASP | close gripper; attach when both fingers touch | 0.9 s |
| LIFT | lift 17 cm | 1.3 s |
| TRANSFER | carry to C and turn the tool to face Robot B | 4.0 s |
| HOLD | wait at C | 2.5 s |
| Patterns | circle 9 s, figure-eight 11 s, sine 8 s (+1.6 s lead-in/out lines) | ~33 s |
| RETURN, FINAL_HOLD | back to C, then hold | 1.5 s + 4.5 s |

Robot A knows where the cube starts because it's on **its own** table (its own world model). It never uses Robot B's camera.

### 5.2 Smooth moves: min-jerk

Straight-line moves use a **min-jerk** time scaling:

```
s(τ) = 10τ³ − 15τ⁴ + 6τ⁵      (τ = time / duration, from 0 to 1)
```

`s` goes from 0 to 1 with **zero velocity and zero acceleration at both ends**, so moves start and stop
smoothly without jerks. Position: `p = p0 + s·(p1 − p0)`. Orientation is blended with **slerp**
(smooth interpolation between two rotations).

### 5.3 The three patterns (in `patterns.py`)

All patterns are offsets from the centre C. θ goes from 0 to 2π over one pattern.

| Pattern | Formula (offset from C) | Size | Time |
|---|---|---|---|
| Circle (flat in the plane) | y = r cos θ, z = r sin θ | r = 12 cm | 9 s |
| Figure-eight (flat in the plane) | y = a sin θ, z = b sin 2θ | a = 14 cm, b = 8.5 cm | 11 s |
| Sine (across the plane) | x = A sin 3θ, z = L − 2Lθ/2π | A = 4 cm, L = 12 cm, 3 waves | 8 s |

**How the sine works:** the cube sweeps **down** from 12 cm above C to 12 cm below C, while moving
**in and out** (towards and away from Robot B) by ±4 cm, three full waves. Both use the same θ, so the path
is an exact sine curve. It lies in the vertical plane y = y0, which is perpendicular to the motion plane.

**Timing law θ(t):** constant speed for most of the pattern, with a short **1.2 s smooth speed-up and slow-down**
(raised cosine) at the start and end. So each pattern starts and ends at rest, the circle is traced evenly,
and the sine waves all have the same width.

```
speed w(t) = w_max · (1 − cos(π t / Tr)) / 2     during ramp-in (0 ≤ t < Tr)
           = w_max                               in the middle
           = mirror image                        during ramp-out
w_max = 2π / (T − Tr)
```

**One shared definition:** Robot A, the GUI drawing, the evaluation and the plots all call `patterns.py`,
so they always agree exactly.

### 5.4 Steering the cube centre, not the gripper tip

When Robot A grasps, it records where the cube centre sits in its tool frame (`obj_in_tool`).
From TRANSFER onwards, the plan describes where the **cube centre** should be, and the tool target is:

```
p_tool = p_cube_target − R_tool · obj_in_tool
```

This removed a 5.8 mm offset that came from where the fingers hold the cube.

### 5.5 Grasping

In GRASP, the fingers close. When **both fingers touch the cube** (contact check), the cube is rigidly
attached to the gripper with a fixed constraint (a standard way to get a stable grasp in simulation).
There's a fallback: if contact isn't confirmed by the end of GRASP, it attaches anyway.

### 5.6 Robot A's control (resolved-rate / Jacobian control) at 240 Hz

Every step:

1. Get the reference pose (position + orientation) from the current segment, and a tiny bit ahead
   to compute the reference velocity `v_ff` (feed-forward).
2. Compute the wanted tool velocity:
   `v = v_ff + Kp · (p_ref − p_current)`,  `ω = ω_ff + Ko · orientation_error`
   (Kp = Ko = 8 /s). Feed-forward follows the path; the error term corrects drift.
3. Turn tool velocity into joint velocities with the **DLS inverse Jacobian** (section 7).
4. Scale down if any joint would exceed its speed limit (keep the direction).
5. Integrate into a joint position command and send it to the motors.

**Accuracy:** the real cube path matches the formulas to 0.03 mm (circle), 0.04 mm (figure-eight)
and 0.05 mm (sine) on average.

---

## 6. Robot B: visual tracking (the main part)

Robot B runs four stages on every 240 Hz tick: **See → Estimate → Decide → Move**.

### 6.1 The camera (`camera.py`)

- RGB + depth image, 320 × 240 pixels, 58° vertical field of view, 30 Hz.
- **Pinhole model:** `fx = fy = (H/2) / tan(fov/2)`, `cx = W/2`, `cy = H/2`.
- Depth comes from the depth buffer, converted to metres: `z = far·near / (far − (far − near)·d)`.
  Small noise (1.5 mm) is added to be realistic.
- **Each frame is stamped** with its capture time and the camera pose at that moment, read from
  **Robot B's own forward kinematics** (its own joint encoders). That's allowed: it's B's own information.

**Delay channel (`LatencyChannel`):** frames go into a queue and come out only after the delay
(33 ms normal, 100 ms stress). In the stress test, 15% of frames are randomly dropped, and there's a 0.6 s blackout.

### 6.2 See: finding the cube (`perception.py`, `MarkerDetector`)

1. Convert the image from RGB to **HSV** (hue, saturation, value). Hue makes colour detection robust to lighting.
2. **Threshold** for orange: hue 0–22 or 172–180, high saturation. This gives a black-and-white mask.
3. **Morphological opening** removes tiny noise specks.
4. Find contours and keep the **largest** blob. Fill it (the cube has dark marker squares that make holes).
5. **Centroid** (u, v) from image moments: `u = m10/m00`, `v = m01/m00`.
6. **Depth:** median depth of the blob's inner pixels (median ignores outliers).
7. **Back-project to 3D** with the pinhole model:
   `X = (u − cx)·z / fx`, `Y = (v − cy)·z / fy` → point on the front face.
   Add half the cube size along the viewing ray to get the **cube centre**.
8. Transform into the world with the camera pose stamped on the frame: `p_world = cam_pos + cam_R · p_cam`.
9. Flag `truncated` if the blob touches the image border (less reliable measurement).

### 6.3 Estimate: the Kalman filter (`ConstantVelocityKF`)

**Why we need it:** each image is already old when it arrives (33 or 100 ms). If B aimed at where the cube
*was*, it would always lag behind. The Kalman filter estimates where the cube **is now**.

**State:** `x = [position (3), velocity (3)]` in the world frame. Model: **constant velocity**
(the cube keeps going the same way unless measurements say otherwise).

- **Predict** (over time dt):
  `x ← F x`, with `F = [[I, dt·I], [0, I]]` (position += velocity · dt)
  `P ← F P Fᵀ + Q` (uncertainty grows; Q comes from random acceleration, q = 3)
- **Update** (when a detection arrives):
  `K = P Hᵀ (H P Hᵀ + R)⁻¹`, `x ← x + K (z − H x)`, `P ← (I − K H) P`
  H picks out the position (the camera measures position only).
  Measurement noise grows with distance: `σ = 3 mm + 0.01·z² (+1 cm if truncated)`.

**Two tricks that matter:**

1. **Update at the capture time.** The filter steps forward to the time the picture was *taken*, not when it arrived.
2. **Latency compensation.** For control, the filter **extrapolates** to the current time:
   `p_now = p + v · (t_now − t_last)`. This cancels the camera delay.
   This is why lag is only 2 ms even though the camera delay is 33 ms.

**Outlier gate:** if a detection is more than 15 cm from where the filter predicted, it's rejected
(for example, a false blob).

### 6.4 The state machine (safe behaviour)

| State | What B does | Switches when |
|---|---|---|
| **WAIT** | parked at home, watching | cube seen in 3 frames in a row, within 0.8 m → TRACK |
| **TRACK** | visual servoing every tick | no detection for 0.35 s → COAST; cube still for 3 s (after moving) → FROZEN |
| **COAST** | follows the filter's prediction; the velocity guess fades out (0.3 s time constant) | cube seen again → TRACK; lost for 1.5 s → HOLD |
| **HOLD** | holds its pose, waits | cube seen → TRACK |
| **FROZEN** | holds its last safe pose (task finished) | cube starts moving again → TRACK |

This is **graceful degradation**: when B loses sight, it doesn't jump. It keeps going on the prediction,
then stops safely, then picks up again when it sees the cube.

**Freeze logic:** B tracks a smoothed speed (low-pass, 0.4 s). Once the cube has moved (>5 cm/s) and then
stays still (<1.2 cm/s) for 3 s, B freezes. In the normal run it acquired the cube at 8.57 s, during the carry.

### 6.5 Decide: where should the camera be?

Given the cube position `p_o` and velocity `v_o` from the filter:

- **Target position:** 0.40 m in front of the cube, on Robot B's side:
  `p_des = p_o + 0.40 · back`  (back = unit vector pointing from the cube towards B)
- **Safety:** the target is clipped to a workspace box in B's base frame, and never closer than 0.25 m to the cube.
- **Target orientation:** a **look-at** rotation that points the camera's z-axis straight at the cube
  (`look_at_rotation`). Because it looks at the cube from where the camera *is now*, the cube stays centred
  even while the position is still catching up.

### 6.6 Move: controlling all 7 joints

1. **Wanted camera velocity (twist):**
   `v = v_o + Kp · (p_des − p_cam)`   (feed-forward cube velocity + correction, Kp = 10 /s, max 0.8 m/s)
   `ω = Ko · log(R_des · R_camᵀ)`      (rotation error as an axis-angle vector, Ko = 10 /s, max 2.5 rad/s)
2. **Joint velocities with DLS and the null space:**
   `q̇ = J⁺ [v; ω] + (I − J⁺ J) q̇₀`
   - The first term does the task.
   - The second term uses the **spare 7th joint** without disturbing the task:
     `q̇₀ = 1.5·(q_home − q) + joint-limit push-back` (push-back starts when a joint passes 80% of its range).
3. **Scale** to 85% of the joint speed limits (keep direction).
4. **Integrate** into a joint position command, clip to soft limits (0.05 rad inside the real limits), send to motors.

Gains Kp = Ko = 10 were chosen by running 8 simulations in parallel with different gains (a gain sweep).

---

## 7. The core maths (explained simply)

### 7.1 Jacobian

The **Jacobian J** (6 × n) tells you how fast the tool moves when the joints move:
`[v; ω] = J · q̇`. We need the opposite (joint speeds for a wanted tool speed), so we invert it.
PyBullet's `calculateJacobian` gives J in the robot base frame; the code rotates it into the world frame.

### 7.2 DLS (damped least squares)

The plain inverse breaks near **singularities** (poses where the arm loses a direction of motion, and joint
speeds blow up). DLS adds a small damping term λ:

```
J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹
```

Damping is **adaptive**: it's ~0 normally and only grows when **manipulability**
`w = √det(J Jᵀ)` drops below a threshold. So it's accurate normally and safe near singularities.

### 7.3 Redundancy and the null space

A camera pose needs 6 numbers (3 position + 3 orientation). The Panda has **7 joints**, so there's **one
spare degree of freedom**. The **null-space projector** `(I − J⁺J)` lets joints move in ways that
**don't move the camera at all**. We use that freedom to stay near a comfortable posture and away from joint
limits. Result: **0 joint-limit hits**.

### 7.4 Orientation error

To compare two rotations, compute `R_des · R_curᵀ` (the rotation still needed) and convert it to an
axis-angle vector (the **log map**). Its direction is the axis, its length is the angle.

### 7.5 Why "integrate the command"?

The motors get both a target position and a target velocity. The code integrates its own command
(`q_cmd += q̇·dt`) instead of adding to the measured angle. Otherwise the motor's position term adds an extra
push on top of the velocity target. Fixing this cut the lag from 37 ms to about 2 ms.

---

## 8. How the results are measured (`evaluation.py`)

The monitor reads the **true** cube position (allowed, because it only observes) every step and logs one CSV row.

| Metric | How it's computed |
|---|---|
| Frame retention | frames where B detected the cube ÷ frames captured |
| In view | true cube centre projected into the image falls inside 320 × 240 |
| Centering error (px) | distance from the projected cube centre to the image centre (160, 120) |
| Depth error (mm) | true depth along the camera axis − 0.40 m |
| Tracking lag (ms) | the time shift that best lines up the camera path with the cube path (minimum RMS difference), with sub-sample refinement |
| Joint-limit hits | steps where any joint is within 0.5° of its limit |
| Clearances | closest distance arm–arm (incl. the cube) and arm–table, via `getClosestPoints` |

Metrics are reported over the **motion phases** (the patterns).

### Final results

| Metric | Nominal | Stress |
|---|---|---|
| Cube inside the image | 100% | 100% |
| Frame retention | 100.0% | 98.2% |
| Centering error, mean / max | 1.0 / 2.2 px | 3.0 / 52.7 px |
| Distance error, mean / max | 0.4 / 2.9 mm | 1.0 / 15.0 mm |
| Tracking lag (camera delay) | 2.3 ms (33 ms) | 52.6 ms (100 ms) |
| Joint-limit hits / violations | 0 / 0 | 0 / 0 |
| Min clearance arm–arm / arm–table | 336 / 103 mm | 335 / 103 mm |
| Robot B at the end | FROZEN | FROZEN |

Pointing error (nominal): 0.26° mean. Robot A path accuracy: 0.03–0.05 mm mean.

---

## 9. Robustness (the stress test)

The `stress` preset turns on everything hard at once:

| Condition | Setting | How B handles it |
|---|---|---|
| Camera delay | 100 ms (3× normal) | Kalman filter predicts to the present time |
| Dropped frames | 15% random | filter keeps predicting between frames |
| Blackout | no images for 0.6 s (25.0–25.6 s) | COAST state; re-locks as soon as the cube is seen |
| Blocked view | a bar hangs in the line of sight | outlier gate + prediction carry it through |
| Sudden speed changes | patterns switch at full speed (no ramps) | filter re-converges in a few frames; speed limits keep it smooth |

The 52 px peak happens at the sudden speed changes: a camera-only follower can only react after it *sees*
the change. Even so, the cube never leaves the image.

---

## 10. Running it

```bash
pip install -r requirements.txt
python run_simulation.py                      # nominal run: CSV, summary, plots, video
python run_simulation.py --preset stress      # stress run
python run_simulation.py --gui --no-video     # watch it (smooth replay)
```

- **GUI replay:** the simulation runs in a background process and the window replays the recorded states at
  real time (60 fps). The camera rendering is slow in software, so live mode would jerk. `--live` is still available.
- **Instant start:** each run saves `replay.pkl` with a fingerprint of the config + code. If nothing changed,
  `--gui` plays immediately.
- **GUI keys:** 1 overview, 2 plane face-on, 3 side view, 4 top, F follow the cube, 0 reset, arrows pan, +/− zoom.
- **Outputs** in `outputs/<preset>/`: `simulation.mp4`, `metrics_log.csv`, `summary.json`, plots, `replay.pkl`.

---

## 11. Design choices (and why)

1. **Kalman filter with prediction** → cancels camera delay (lag 2 ms vs 33 ms delay).
2. **Look-at orientation from the current camera position** → the cube stays centred even while the camera
   is still moving into place.
3. **Velocity feed-forward** (`v = v_o + Kp·error`) → B moves *with* the cube instead of chasing it.
4. **Using the 7th joint (null space)** → keeps a good posture and avoids joint limits.
5. **State machine** → safe behaviour when the cube is lost (coast, hold, re-acquire, freeze).
6. **Separate monitor** → measures with ground truth but never feeds back, so the results are honest.
7. **One shared pattern definition** → the robot, plots and evaluation can't disagree.

### Limitations (be ready to say these)

- The cube is attached by a fixed joint once the fingers touch, not held by friction.
- Detection is colour-based; a real system would use an ArUco/AprilTag marker for full 6-D pose.
- The camera is rendered in software (TinyRenderer), which limits simulation speed.
- Robot A follows a fixed plan; it doesn't react to Robot B.

---

## 12. Interview questions to practise

**Q: What does "decentralized" mean here?**
B uses only its own camera and its own joint sensors. It gets no data from A. In the code, `robot_b.update()`
only receives camera frames.

**Q: Why do you need a Kalman filter?**
Images arrive late (33–100 ms). The filter smooths noisy detections, estimates velocity, and predicts where the
cube is *now*, which cancels the delay.

**Q: What is the state of your Kalman filter?**
Position and velocity in 3-D (6 numbers), with a constant-velocity model.

**Q: How do you get 3-D position from an image?**
Find the cube's centroid in pixels, read its depth, then back-project with the pinhole model
(X = (u−cx)z/fx, Y = (v−cy)z/fy), and transform to world with the camera pose.

**Q: What is a Jacobian and why DLS?**
It maps joint speeds to tool speed. DLS adds damping so joint speeds don't explode near singularities.

**Q: Why a 7-DoF arm? What is the null space?**
The camera needs 6 DoF, so one is spare. Null-space motion moves the joints without moving the camera; we use it
to keep a good posture and avoid joint limits.

**Q: How did you measure tracking lag?**
Found the time shift that makes the camera's path line up best with the cube's path (minimum RMS error).

**Q: What happens if the camera loses the cube?**
COAST on the prediction for up to 1.5 s, then HOLD the pose, then re-acquire when it's seen again.

**Q: How do you keep the motion smooth?**
Min-jerk for straight moves, raised-cosine speed ramps in the patterns, speed limits on joints and on the
camera's Cartesian speed.

**Q: How do you know the results are true?**
A separate monitor measures everything from ground truth. It never feeds back into the controllers.

**Q: What would you improve?**
Use an AprilTag for full pose, a friction-based grasp, a GPU renderer, and test with a real camera/robot.

---

## 13. Key numbers to remember

| | |
|---|---|
| Physics / control rate | 240 Hz |
| Camera | 30 Hz, 320 × 240, 58° FOV |
| Camera delay | 33 ms (normal), 100 ms (stress) |
| Stand-off distance | 0.40 m (never closer than 0.25 m) |
| Centre point C | (−0.15, 0.0, 1.10) m |
| Circle | r = 12 cm, 9 s |
| Figure-eight | 14 × 8.5 cm, 11 s |
| Sine | ±4 cm, 3 waves, 24 cm sweep, 8 s |
| Gains (B) | Kp = Ko = 10 /s |
| Results (nominal) | 100% in view, ~1 px, 0.4 mm, 2 ms lag, 0 limit hits |
