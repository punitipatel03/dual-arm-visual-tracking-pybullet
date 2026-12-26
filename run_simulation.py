#!/usr/bin/env python3
"""
Visual-guided dual-arm synchronization with decentralized control (PyBullet).

    python run_simulation.py                 # headless, nominal, video + CSV + plots
    python run_simulation.py --gui           # GUI: simulate, then smooth real-time replay
    python run_simulation.py --gui --live    # GUI driven live by the simulation loop
    python run_simulation.py --preset stress # latency / dropouts / occluder / abrupt

Main loop (fixed step dt = 1/240 s):
    1. Robot A (leader)  : its own plan -> joint commands
    2. Robot B camera    : every 1/30 s render RGB-D from B's tip -> channel
    3. channel           : deliver frames older than the latency
    4. Robot B (follower): frames + own joints only -> joint commands
    5. stepSimulation
    6. ground-truth monitor logs metrics (observer only)
"""
import argparse
import os
import sys
import time

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dualarm.config import make_config                      # noqa: E402
from dualarm.scene import Scene                              # noqa: E402
from dualarm.robot_a import RobotA                           # noqa: E402
from dualarm.robot_b import RobotB                           # noqa: E402
from dualarm.camera import TipCamera, LatencyChannel         # noqa: E402
from dualarm.evaluation import GroundTruthMonitor, pattern_path_error  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gui", action="store_true",
                    help="open the PyBullet GUI: the run is simulated headless first, then replayed "
                         "at exact real time (smooth 60 fps, every pose taken from the physics run)")
    ap.add_argument("--live", action="store_true",
                    help="GUI: show the simulation live instead (slower than real time on CPUs "
                         "without a fast renderer, because Robot B's camera is software-rendered)")
    ap.add_argument("--fast", action="store_true", help="live GUI without real-time pacing")
    ap.add_argument("--resim", action="store_true",
                    help="GUI: simulate again even if a saved run with the same config and code exists")
    ap.add_argument("--record", default=None, help=argparse.SUPPRESS)   # internal: replay data file
    ap.add_argument("--close", action="store_true", help="GUI: close the window when the run ends")
    ap.add_argument("--show-ideal", action="store_true", help="GUI: also draw the commanded ideal patterns")
    ap.add_argument("--preset", default="nominal", choices=["nominal", "stress"])
    ap.add_argument("--out", default=None, help="output folder (default outputs/<preset>)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--latency-ms", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None, help="random frame-loss probability")
    ap.add_argument("--occluder", action="store_true", help="add the occluder bar")
    ap.add_argument("--abrupt", action="store_true", help="constant-speed patterns (discontinuities)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                    help="override any config value, e.g. --set follower.kp_pos=10")
    return ap.parse_args()


def _no_power_throttling():
    """
    Windows 11 puts background processes without a window (the GUI's
    simulation process, headless video renders) into "efficiency mode", which
    can slow them several times. Opt this process out (no effect elsewhere).
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        class PPT(ctypes.Structure):          # PROCESS_POWER_THROTTLING_STATE
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        st = PPT(1, 0x1 | 0x4, 0)             # execution speed + timer resolution: not throttled
        k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x8000)     # ABOVE_NORMAL_PRIORITY_CLASS
    except Exception:
        pass


def _setup_gui():
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)   # free keys for camera control


def _movable(body):
    return [j for j in range(p.getNumJoints(body)) if p.getJointInfo(body, j)[2] != p.JOINT_FIXED]


def _q(body, joints):
    return [s[0] for s in p.getJointStates(body, joints)]


ROW_KEYS = ("t", "phase_A", "state_B", "obj_x", "obj_y", "obj_z", "cam_x", "cam_y", "cam_z",
            "est_x", "est_y", "est_z")


def _run_key(cfg):
    """Fingerprint of the configuration and of all simulation code: a saved run
    is replayed only if both are unchanged."""
    import hashlib
    h = hashlib.sha1(repr(cfg).encode())
    root = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(root, "run_simulation.py")] + sorted(
        os.path.join(root, "dualarm", n) for n in os.listdir(os.path.join(root, "dualarm")) if n.endswith(".py"))
    for fn in files:
        with open(fn, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


class _ChunkWriter:
    """Child side of the GUI replay: hands recorded frames to the window
    process every ~1 s as numbered pickle files (written atomically)."""

    def __init__(self, base):
        self.base, self.n, self.buf, self.all = base, 0, [], []

    def add(self, frame):
        self.all.append(frame)
        if self.base is None:              # normal run: only keep the frames for replay.pkl
            return
        self.buf.append(frame)
        if len(self.buf) >= 60:
            self.flush()

    def flush(self, done=False):
        import pickle
        if self.base is None:
            return
        if self.buf:
            tmp = f"{self.base}.{self.n}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(self.buf, fh)
            os.replace(tmp, f"{self.base}.{self.n}.pkl")
            self.n, self.buf = self.n + 1, []
        if done:
            open(f"{self.base}.done", "w").close()


def _gui_replay(args, cfg):
    """
    Default GUI mode. The window opens at once. The run is simulated headless
    in a child process (same arguments, full speed, its own CSV/plots/video)
    that streams its recorded states to this window every second. Playback
    starts as soon as enough is buffered to run smoothly to the end, at exact
    real time (60 fps). Every frame is a recorded physics state (joint angles
    of both arms and the object pose): nothing is interpolated or re-planned.
    """
    import pickle
    import queue
    import subprocess
    import tempfile
    import threading
    from dualarm.gui_view import draw_guides, CameraKeys, Traces
    p.connect(p.GUI)
    _setup_gui()
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
    scene = Scene(cfg)
    draw_guides(cfg, show_ideal=args.show_ideal)
    p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
    # robots stand in their home poses until playback starts
    ra = RobotA(scene.robot_a, scene.object, scene.object_start, cfg)
    RobotB(scene.robot_b, TipCamera(scene.robot_b, cfg.camera, np.random.default_rng(0)), cfg)
    t_total = sum(sg.duration for sg in ra.segments) + 1.0       # expected run length [s]
    jA, jB = _movable(scene.robot_a), _movable(scene.robot_b)
    cam_keys, traces = CameraKeys(cfg), Traces(cfg)
    x0, y0, z0 = cfg.motion.hold_point
    hud_pos = [x0, y0 - 0.30, z0 + 0.42]
    hud = p.addUserDebugText("preparing the run ...", hud_pos, [0.8, 0.1, 0.1], 1.6)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", args.preset)
    frames, n_chunk, done, proc = [], 0, False, None
    cache = os.path.join(out, "replay.pkl")
    if not args.resim and os.path.exists(cache):
        try:
            with open(cache, "rb") as fh:
                data = pickle.load(fh)
            if data.get("key") == _run_key(cfg):
                frames, done = data["frames"], True
                print(f"[gui] same config and code as the saved run ({cache}): replaying it now "
                      f"(use --resim to simulate again)")
        except Exception:
            frames, done = [], False
    base = os.path.join(tempfile.gettempdir(), f"dualarm_replay_{os.getpid()}")
    lines = queue.Queue()
    if not done:
        argv = [a for a in sys.argv[1:] if a not in ("--gui", "--close", "--resim")] + ["--record", base]
        print("[gui] window open - the run is simulated in the background and playback starts as soon "
              "as enough is buffered")
        proc = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__)] + argv,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout], daemon=True).start()
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)     # lighter window while buffering

    dt = 1.0 / cfg.sim.physics_hz
    first = None              # (wall time, sim time) of the first streamed frames
    play0 = None              # wall-clock time of simulated t = 0 during playback
    i, last, shown = 0, None, []
    try:
        while True:
            # console output of the simulation
            while not lines.empty():
                ln = lines.get()
                if not ln.startswith(("b3", "argv", "pybullet build")):
                    print(ln, end="")
            # new recorded frames
            while os.path.exists(f"{base}.{n_chunk}.pkl"):
                fn = f"{base}.{n_chunk}.pkl"
                with open(fn, "rb") as fh:
                    frames += pickle.load(fh)
                os.remove(fn)
                n_chunk += 1
            if not done and os.path.exists(f"{base}.done"):
                done = True
                os.remove(f"{base}.done")
            if proc is not None and proc.poll() is not None and not done and lines.empty():
                print("[gui] simulation stopped with an error - see the messages above")
                break
            t_have = frames[-1][0] * dt if frames else 0.0

            if play0 is None:
                # start once the buffer lets playback reach the end without waiting
                # simulation speed measured from the streamed frames (startup time excluded)
                if frames and first is None:
                    first = (time.time(), t_have)
                ok = False
                if first is not None and t_have - first[1] >= 1.0:
                    rate = (time.time() - first[0]) / (t_have - first[1])       # wall s per sim s
                    need = t_total - (t_total - 1.0) / max(1.1 * rate, 1e-3)    # buffer to never run dry
                    ok = t_have >= need
                if frames and (done or ok):
                    play0 = time.time()
                    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
                    print("[gui] playback started (real time, 60 fps)")
                else:
                    p.addUserDebugText(f"preparing the run ... {t_have:4.1f} s of ~{t_total:.0f} s buffered "
                                       f"(playback starts automatically)", hud_pos, [0.8, 0.1, 0.1], 1.6,
                                       replaceItemUniqueId=hud)
                    cam_keys.poll()
                    time.sleep(0.1)
                    continue

            # newest frame that is due by the wall clock
            due = (time.time() - play0) / dt
            if i + 1 >= len(frames) and not done and frames[-1][0] < due:
                play0 += 0.02                         # buffer ran dry: hold the clock
                time.sleep(0.02)
                continue
            while i + 1 < len(frames) and frames[i + 1][0] <= due:
                i += 1
            step, qa, qb, pos, orn, row = frames[i]
            shown.append(time.time())
            for j, q in zip(jA, qa):
                p.resetJointState(scene.robot_a, j, q)
            for j, q in zip(jB, qb):
                p.resetJointState(scene.robot_b, j, q)
            p.resetBasePositionAndOrientation(scene.object, pos, orn)
            states = (row["phase_A"], row["state_B"])
            if states != last:
                p.addUserDebugText(f"t = {row['t']:.1f} s   A: {states[0]}   B: {states[1]}",
                                   hud_pos, [0.1, 0.1, 0.1], 1.4, replaceItemUniqueId=hud)
                last = states
            traces.update(step, row)
            cam_keys.poll(row)
            if done and i == len(frames) - 1:
                break
            if i + 1 < len(frames):
                time.sleep(max(0.0, play0 + frames[i + 1][0] * dt - time.time()))
                i += 1
    except p.error:                       # window closed
        if proc is not None and proc.poll() is None:
            proc.terminate()
        return None
    if proc is not None:
        proc.wait()
    while not lines.empty():
        ln = lines.get()
        if not ln.startswith(("b3", "argv", "pybullet build")):
            print(ln, end="")
    if len(shown) > 2:
        g = np.diff(shown)
        print(f"[gui] replay: {len(shown)} frames in {shown[-1] - shown[0]:.1f} s wall for "
              f"{frames[-1][0] * dt:.1f} s simulated ({len(shown) / (shown[-1] - shown[0]):.0f} fps, "
              f"frame gap p99 {1000 * np.percentile(g, 99):.0f} ms)")
    return cam_keys


def main():
    args = parse()
    _no_power_throttling()
    cfg = make_config(args.preset)
    if args.latency_ms is not None:
        cfg.camera.latency_s = args.latency_ms / 1000.0
    if args.dropout is not None:
        cfg.camera.dropout_prob = args.dropout
    if args.occluder:
        cfg.scene.occluder = True
    if args.abrupt:
        cfg.motion.abrupt = True
    for item in args.set:
        key, val = item.split("=", 1)
        sec, field = key.split(".")
        obj = getattr(cfg, sec)
        cur = getattr(obj, field)
        setattr(obj, field, type(cur)(float(val)) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else val)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", args.preset)
    os.makedirs(out, exist_ok=True)

    live = args.gui and args.live
    if args.gui and not live:
        cam_keys = _gui_replay(args, cfg)
        _keep_open(args, cam_keys)
        return
    p.connect(p.GUI if live else p.DIRECT)
    if live:
        _setup_gui()
    p.setTimeStep(1.0 / cfg.sim.physics_hz)
    rng = np.random.default_rng(cfg.sim.seed)

    # ------------------------------------------------------------- build
    scene = Scene(cfg)
    robot_a = RobotA(scene.robot_a, scene.object, scene.object_start, cfg)
    camera = TipCamera(scene.robot_b, cfg.camera, rng)
    channel = LatencyChannel(cfg.camera, rng)
    # Robot B gets ONLY its own body + its own camera: nothing about A / object.
    robot_b = RobotB(scene.robot_b, camera, cfg)
    monitor = GroundTruthMonitor(scene, robot_a, robot_b, camera, cfg)
    for _ in range(60):                     # settle object / motors at t < 0
        robot_a._send(); robot_b._send(); p.stepSimulation()

    if live:
        from dualarm.gui_view import draw_guides, Traces, CameraKeys
        draw_guides(cfg, show_ideal=args.show_ideal)
        traces = Traces(cfg)
        cam_keys = CameraKeys(cfg)
        print("[gui] camera: arrows pan, +/- zoom, 1 overview, 2 plane face-on, 3 side, 4 top, 0 reset, f follow cube;"
              " mouse: Ctrl+left-drag rotate, Ctrl+middle-drag pan, wheel zoom")
        hud_id = p.addUserDebugText("", [-0.9, -0.6, 1.6], [0.1, 0.1, 0.1], 1.3)

    dt = 1.0 / cfg.sim.physics_hz
    cam_every = cfg.sim.physics_hz // cfg.sim.camera_hz
    print(f"[sim] preset={args.preset} latency={cfg.camera.latency_s*1000:.0f} ms "
          f"dropout={cfg.camera.dropout_prob:.2f} occluder={cfg.scene.occluder} abrupt={cfg.motion.abrupt}")
    print(f"[sim] Robot B home q = {np.round(robot_b.q_home, 3).tolist()}")

    rec_every = cfg.sim.physics_hz // 60          # replay frames at 60 Hz
    jA, jB = _movable(scene.robot_a), _movable(scene.robot_b)
    writer = _ChunkWriter(args.record)            # every run keeps a replay (GUI starts instantly)
    step, t, done_since, wall0 = 0, 0.0, None, time.time()
    last_states = (None, None)
    while t < cfg.sim.max_duration_s:
        t = step * dt
        robot_a.update(t)
        if step % cam_every == 0:
            channel.push(camera.capture(t))
        robot_b.update(t, channel.receive(t))
        p.stepSimulation()
        monitor.step(t)
        if step % cam_every == 0:
            monitor.on_camera_frame(t, robot_b.last_det is not None,
                                    robot_b.state in ("TRACK", "COAST", "HOLD"), robot_a.phase)

        if step % (5 * cfg.sim.physics_hz) == 0 and step > 0:
            print(f"[{t:6.2f}s] progress: wall {time.time() - wall0:6.1f} s", flush=True)
        states = (robot_a.phase, robot_b.state)
        if states != last_states:
            print(f"[{t:6.2f}s] Robot A: {states[0]:<15} Robot B: {states[1]}")
            last_states = states
            if live:
                p.addUserDebugText(f"A: {states[0]}   B: {states[1]}", [-0.9, -0.6, 1.6],
                                   [0.1, 0.1, 0.1], 1.3, replaceItemUniqueId=hud_id)
        if step % rec_every == 0:
            pos, orn = p.getBasePositionAndOrientation(scene.object)
            r = monitor.rows[-1]
            writer.add((step, _q(scene.robot_a, jA), _q(scene.robot_b, jB), pos, orn,
                        {k: r[k] for k in ROW_KEYS}))
        if live:
            traces.update(step, monitor.rows[-1])
            if step % 8 == 0:
                cam_keys.poll(monitor.rows[-1])
        if live and not args.fast:
            lag = t - (time.time() - wall0)
            if lag > 0:
                time.sleep(lag)

        # finish: A done and B frozen (settled) -> stop shortly after
        if robot_a.done and (robot_b.state in ("FROZEN", "HOLD", "WAIT")):
            done_since = done_since if done_since is not None else t
            if t - done_since > 0.5:
                break
        elif robot_a.done:
            done_since = None
            if t > cfg.sim.max_duration_s - 0.1:
                break
        step += 1

    # ----------------------------------------------------------- results
    writer.flush(done=True)                 # GUI child: hand the last frames over at once
    import pickle                           # keep the run: a later --gui replays it instantly
    with open(os.path.join(out, "replay.pkl"), "wb") as fh:
        pickle.dump({"key": _run_key(cfg), "frames": writer.all}, fh)
    res = monitor.summary(robot_b, channel)
    res["sim_time_s"] = t
    res["wall_time_s"] = time.time() - wall0
    csv_path = os.path.join(out, "metrics_log.csv")
    monitor.write_csv(csv_path)
    res["robot_a_path_error"] = pattern_path_error(csv_path, cfg)
    print(monitor.format_summary(res))
    for k, v in res["robot_a_path_error"].items():
        print(f"  Robot A {k:<9} path error : mean {v['mean_mm']:.2f} mm | max {v['max_mm']:.2f} mm"
              f" | motion along plane normal +-{v['perp_amp_mm']:.1f} mm")
    monitor.save_summary(res, os.path.join(out, "summary.json"))
    print(f"[sim] CSV     -> {csv_path}")
    print(f"[sim] summary -> {os.path.join(out, 'summary.json')}")
    if not args.no_video:
        # rendered after the run from the recorded states, in parallel on all CPU cores
        from dualarm.video_parallel import render_video
        w0 = time.time()
        print("[sim] rendering video in parallel ...", flush=True)
        print(f"[sim] video   -> {render_video(cfg, out)}  ({time.time() - w0:.0f} s)")
    if not args.no_plots:
        from dualarm.plots import make_plots
        for f in make_plots(csv_path, out, cfg):
            print(f"[sim] plot    -> {f}")
    if live:
        _keep_open(args, cam_keys)
    if p.isConnected():
        p.disconnect()


def _keep_open(args, cam_keys):
    if cam_keys is not None and not args.close and p.isConnected():
        print("[gui] run finished - inspect the traces (arrows / +/- / 1-4), close the window to exit")
        try:
            while p.isConnected():
                cam_keys.poll()
                time.sleep(0.03)
        except p.error:
            pass
    if p.isConnected():
        p.disconnect()


if __name__ == "__main__":
    main()
