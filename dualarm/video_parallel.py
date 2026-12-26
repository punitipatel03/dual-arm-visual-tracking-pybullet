"""
Parallel MP4 rendering from a recorded run.

The overview video is rendered in software (TinyRenderer, 960x540), which is
far slower than the simulation itself. Instead of drawing it frame by frame
inside the simulation loop, the finished run is split into chunks that are
rendered at the same time on all CPU cores, then joined into one MP4.

Every video frame is built from recorded data only:
  * scene state   : joint angles of both arms + object pose (replay.pkl, 60 Hz)
  * HUD / phases  : the per-step CSV log (phase, state, centering/depth error)
  * B camera inset: Robot B's camera re-rendered at the state of the newest
                    frame B could have received (capture time = latest 30 Hz
                    tick older than the camera latency, holding the last frame
                    during blackouts), with B's own marker detector drawn on it.
"""
import csv
import math
import os
import pickle
from multiprocessing import Pool

import cv2
import numpy as np


def _load_rows(csv_path):
    keep = ("phase_A", "state_B", "obj_x", "obj_y", "obj_z", "center_err_px", "depth_err_m")
    rows = []
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({k: r[k] for k in keep})
    return rows


def _f(x):
    return float(x) if x not in ("", None) else float("nan")


def _worker(job):
    cfg, replay_path, csv_path, part_path, k0, k1 = job
    import pybullet as p
    from .scene import Scene
    from .camera import TipCamera
    from .perception import MarkerDetector
    from .recorder import VideoRecorder

    with open(replay_path, "rb") as fh:
        frames = pickle.load(fh)["frames"]
    by_step = {fr[0]: fr for fr in frames}
    rows = _load_rows(csv_path)

    p.connect(p.DIRECT)
    scene = Scene(cfg)
    jA = [j for j in range(p.getNumJoints(scene.robot_a)) if p.getJointInfo(scene.robot_a, j)[2] != p.JOINT_FIXED]
    jB = [j for j in range(p.getNumJoints(scene.robot_b)) if p.getJointInfo(scene.robot_b, j)[2] != p.JOINT_FIXED]
    cam = TipCamera(scene.robot_b, cfg.camera, np.random.default_rng(0))
    det = MarkerDetector(cam, cfg.scene.object_size)
    rec = VideoRecorder(part_path, cfg)

    hz = cfg.sim.physics_hz
    vid_every, cam_every = hz // 30, hz // cfg.sim.camera_hz
    lat_steps = int(round(cfg.camera.latency_s * hz))
    blackouts = [(int(a * hz), int(b * hz)) for a, b in cfg.camera.blackouts]
    last_step = frames[-1][0]

    def nearest(step):
        step = max(0, min(step, last_step))
        return by_step.get(step) or by_step[step - step % 4]

    def apply(step):
        _, qa, qb, pos, orn, _ = nearest(step)
        for j, q in zip(jA, qa):
            p.resetJointState(scene.robot_a, j, q)
        for j, q in zip(jB, qb):
            p.resetJointState(scene.robot_b, j, q)
        p.resetBasePositionAndOrientation(scene.object, pos, orn)

    # rebuild the object trail drawn before this chunk
    for k in range(0, k0):
        s = k * vid_every
        r = rows[min(s, len(rows) - 1)]
        rec.add_trail([_f(r["obj_x"]), _f(r["obj_y"]), _f(r["obj_z"])], r["phase_A"])

    for k in range(k0, k1):
        s = k * vid_every
        r = rows[min(s, len(rows) - 1)]
        # newest camera frame Robot B could have at step s
        cs = (s - lat_steps) // cam_every * cam_every
        for a, b in blackouts:
            if a <= cs < b:
                cs = (a - 1) // cam_every * cam_every
        frame, d = None, None
        if cs >= 0:
            apply(cs)
            frame = cam.capture(cs / hz)
            d = det.detect(frame)
        apply(s)
        rec.frame(s / hz, np.array([_f(r["obj_x"]), _f(r["obj_y"]), _f(r["obj_z"])]), r["phase_A"],
                  r["state_B"], frame, d, _f(r["center_err_px"]), _f(r["depth_err_m"]))
    rec.close()
    p.disconnect()
    return part_path


def render_video(cfg, out_dir, workers=None):
    """Render out_dir/simulation.mp4 from out_dir/replay.pkl + metrics_log.csv in parallel."""
    replay_path = os.path.join(out_dir, "replay.pkl")
    csv_path = os.path.join(out_dir, "metrics_log.csv")
    with open(replay_path, "rb") as fh:
        last_step = pickle.load(fh)["frames"][-1][0]
    n_frames = last_step // (cfg.sim.physics_hz // 30) + 1
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    size = math.ceil(n_frames / workers)
    jobs = [(cfg, replay_path, csv_path, os.path.join(out_dir, f"_part{i:02d}.mp4"),
             i * size, min(n_frames, (i + 1) * size)) for i in range(workers) if i * size < n_frames]
    with Pool(len(jobs)) as pool:
        parts = pool.map(_worker, jobs)
    final = os.path.join(out_dir, "simulation.mp4")
    first = cv2.VideoCapture(parts[0])
    W, H = int(first.get(3)), int(first.get(4))
    first.release()
    out = cv2.VideoWriter(final, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for part in parts:
        c = cv2.VideoCapture(part)
        while True:
            ok, img = c.read()
            if not ok:
                break
            out.write(img)
        c.release()
        os.remove(part)
    out.release()
    return final
