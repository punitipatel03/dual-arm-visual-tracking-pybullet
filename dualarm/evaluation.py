"""
Ground-truth evaluation (OFFLINE OBSERVER - never fed back to any controller).

Logs one row per physics step and computes the accuracy / safety metrics:
  * frame retention (%)            detected frames / frames captured while tracking
  * 2-D centering error            |projection of true object centre - image centre|
  * depth error                    (true depth along optical axis) - standoff
  * pointing error                 angle between optical axis and line of sight
  * tracking lag                   time shift best aligning camera and object paths
  * joint-limit hits / violations  per robot
  * minimum clearances             arm-arm (incl. held object) and arm-table
"""
import csv
import json
import math

import numpy as np
import pybullet as p

MOTION_PHASES = ("CIRCLE_LEADIN", "CIRCLE", "CIRCLE_LEADOUT", "LISSAJOUS", "SINE_LEADIN", "SINE", "SINE_LEADOUT", "RETURN")


class GroundTruthMonitor:
    def __init__(self, scene, robot_a, robot_b, camera, cfg):
        self.s, self.A, self.B, self.cam, self.cfg = scene, robot_a, robot_b, camera, cfg
        self.rows = []
        self.frames = []            # (t, detected, tracking, phase)
        self.clear = {"arm_arm": 9.0, "arm_table": 9.0, "arm_table_track": 9.0}
        self.last_clear = (float("nan"), float("nan"))
        self.limit_hits = {"A": 0, "B": 0}
        self.violations = {"A": 0, "B": 0}

    # ------------------------------------------------------------ sampling
    def _clearances(self):
        s = self.s
        d_aa = min([c[8] for c in p.getClosestPoints(s.robot_a, s.robot_b, 1.0)] +
                   [c[8] for c in p.getClosestPoints(s.object, s.robot_b, 1.0)] + [1.0])
        d_at = 1.0
        for body, links in ((s.robot_a, range(1, 10)), (s.robot_b, range(1, 10))):
            for tb in s.tables:
                for l in links:
                    for c in p.getClosestPoints(body, tb, 0.6, linkIndexA=l):
                        d_at = min(d_at, c[8])
        return d_aa, d_at

    def on_camera_frame(self, t, detected, tracking, phase):
        self.frames.append((t, bool(detected), bool(tracking), phase))
        d_aa, d_at = self._clearances()
        self.last_clear = (d_aa, d_at)
        self.clear["arm_arm"] = min(self.clear["arm_arm"], d_aa)
        self.clear["arm_table"] = min(self.clear["arm_table"], d_at)
        if tracking:
            self.clear["arm_table_track"] = min(self.clear["arm_table_track"], d_at)

    def _limits(self, key, arm):
        q, _ = arm.joint_state()
        tol = math.radians(0.5)
        hit = np.any((q <= arm.lower + tol) | (q >= arm.upper - tol))
        vio = np.any((q < arm.lower - 1e-3) | (q > arm.upper + 1e-3))
        self.limit_hits[key] += int(hit)
        self.violations[key] += int(vio)
        return q

    def step(self, t):
        cam, B, fc = self.cam, self.B, self.cfg.follower
        p_obj = np.array(p.getBasePositionAndOrientation(self.s.object)[0])
        p_cam, R_cam = cam.pose()
        rel = R_cam.T @ (p_obj - p_cam)                 # object in optical frame
        z = rel[2]
        if z > 1e-3:
            u = cam.fx * rel[0] / z + cam.cx
            v = cam.fy * rel[1] / z + cam.cy
            in_view = 0 <= u < cam.W and 0 <= v < cam.H
        else:
            u = v = float("nan")
            in_view = False
        e_px = math.hypot(u - cam.cx, v - cam.cy) if z > 1e-3 else float("nan")
        ang = math.degrees(math.acos(max(-1, min(1, z / max(np.linalg.norm(rel), 1e-9)))))
        offs = (p_cam - p_obj) - fc.standoff_m * B.back
        qA = self._limits("A", self.A.arm)
        qB = self._limits("B", B.arm)
        est = B.estimate(t)
        row = {
            "t": round(t, 5), "phase_A": self.A.phase, "state_B": B.state,
            "obj_x": p_obj[0], "obj_y": p_obj[1], "obj_z": p_obj[2],
            "cam_x": p_cam[0], "cam_y": p_cam[1], "cam_z": p_cam[2],
            "est_x": est[0] if est is not None else "", "est_y": est[1] if est is not None else "",
            "est_z": est[2] if est is not None else "",
            "u_px": u, "v_px": v, "in_view": int(in_view),
            "center_err_px": e_px, "center_err_norm": e_px / (0.5 * math.hypot(cam.W, cam.H)),
            "depth_m": z, "depth_err_m": z - fc.standoff_m, "point_err_deg": ang,
            "rel_pose_err_m": float(np.linalg.norm(offs)),
            "detected": int(B.last_det is not None),
            "manipulability_B": B.manip,
            "clear_arm_arm_m": self.last_clear[0], "clear_arm_table_m": self.last_clear[1],
        }
        for i, qi in enumerate(qB):
            row[f"qB{i + 1}"] = qi
        for i, qi in enumerate(qA):
            row[f"qA{i + 1}"] = qi
        self.rows.append(row)

    # ------------------------------------------------------------- results
    def write_csv(self, path):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)

    @staticmethod
    def _lag_ms(rows):
        """
        Tracking lag = time shift tau that best aligns the camera path with the
        object path in the motion plane (y, z; the stand-off offset lies along
        x so it does not bias the fit):
            tau* = argmin_tau  RMS( cam_yz(t) - obj_yz(t - tau) )
        evaluated on the 240 Hz log, with parabolic sub-sample refinement.
        """
        if len(rows) < 50:
            return float("nan")
        dt = rows[1]["t"] - rows[0]["t"]
        O = np.array([[r["obj_y"], r["obj_z"]] for r in rows])
        C = np.array([[r["cam_y"], r["cam_z"]] for r in rows])
        K = int(0.4 / dt)
        ks = np.arange(-K, K + 1)
        err = []
        for k in ks:                       # camera compared with object k steps earlier
            if k >= 0:
                d = C[K:len(C) - K] - O[K - k:len(O) - K - k]
            else:
                d = C[K:len(C) - K] - O[K - k:len(O) - K - k]
            err.append(np.sqrt(np.mean(np.sum(d ** 2, 1))))
        err = np.array(err)
        i = int(np.argmin(err))
        frac = 0.0
        if 0 < i < len(err) - 1:           # parabolic sub-sample refinement
            den = err[i - 1] - 2 * err[i] + err[i + 1]
            frac = 0.5 * (err[i - 1] - err[i + 1]) / den if den != 0 else 0.0
        return 1000.0 * (ks[i] + frac) * dt

    def summary(self, B, channel):
        rows = self.rows
        t_acq = B.t_acquired
        track = [r for r in rows if t_acq is not None and r["t"] >= t_acq]
        motion = [r for r in rows if r["phase_A"] in MOTION_PHASES]
        fr_track = [f for f in self.frames if f[2]]
        fr_motion = [f for f in self.frames if f[3] in MOTION_PHASES]

        def stats(rs, key):
            a = np.array([r[key] for r in rs], float)
            a = a[np.isfinite(a)]
            if a.size == 0:
                return {"mean": float("nan"), "max": float("nan"), "rms": float("nan")}
            return {"mean": float(np.mean(np.abs(a))), "max": float(np.max(np.abs(a))),
                    "rms": float(np.sqrt(np.mean(a ** 2)))}

        def pct(fs, idx):
            return 100.0 * sum(f[idx] for f in fs) / max(len(fs), 1)

        res = {
            "acquisition_time_s": t_acq,
            "final_state_B": B.state,
            "frames_captured": channel.sent, "frames_dropped_channel": channel.dropped,
            "frame_retention_tracking_pct": pct(fr_track, 1),
            "frame_retention_motion_pct": pct(fr_motion, 1),
            "in_view_motion_pct": 100.0 * np.mean([r["in_view"] for r in motion]) if motion else float("nan"),
            "center_err_px_motion": stats(motion, "center_err_px"),
            "center_err_norm_motion": stats(motion, "center_err_norm"),
            "depth_err_m_motion": stats(motion, "depth_err_m"),
            "point_err_deg_motion": stats(motion, "point_err_deg"),
            "rel_pose_err_m_motion": stats(motion, "rel_pose_err_m"),
            "center_err_px_tracking": stats(track, "center_err_px"),
            "depth_err_m_tracking": stats(track, "depth_err_m"),
            "tracking_lag_ms": self._lag_ms(motion),
            "tracking_lag_method": "argmin_tau RMS(cam_yz(t) - obj_yz(t - tau)), motion phases",
            "camera_latency_ms": 1000 * self.cfg.camera.latency_s,
            "joint_limit_hits_steps": dict(self.limit_hits),
            "joint_limit_violations_steps": dict(self.violations),
            "soft_limit_clamps_B": B.soft_limit_hits,
            "min_clearance_arm_arm_m": self.clear["arm_arm"],
            "min_clearance_arm_table_m_overall": self.clear["arm_table"],
            "min_clearance_arm_table_m_tracking": self.clear["arm_table_track"],
        }
        return res

    @staticmethod
    def save_summary(res, path):
        with open(path, "w") as fh:
            json.dump(res, fh, indent=2, default=float)

    @staticmethod
    def format_summary(res):
        c, d, a = res["center_err_px_motion"], res["depth_err_m_motion"], res["point_err_deg_motion"]
        L = [
            "=" * 66,
            "  FINISH SUMMARY  -  decentralized visual tracking (motion phases)",
            "=" * 66,
            f"  Robot B acquisition time      : {res['acquisition_time_s']:.2f} s" if res['acquisition_time_s'] is not None else "  Robot B acquisition time      : never",
            f"  Robot B final state           : {res['final_state_B']}",
            f"  Frames captured / dropped     : {res['frames_captured']} / {res['frames_dropped_channel']}",
            f"  Frame retention (tracking)    : {res['frame_retention_tracking_pct']:.1f} %",
            f"  Frame retention (motion)      : {res['frame_retention_motion_pct']:.1f} %",
            f"  Object inside image (motion)  : {res['in_view_motion_pct']:.1f} %",
            f"  2-D centering error  [px]     : mean {c['mean']:.2f} | rms {c['rms']:.2f} | max {c['max']:.2f}",
            f"  Pointing error       [deg]    : mean {a['mean']:.2f} | max {a['max']:.2f}",
            f"  Depth error          [mm]     : mean {1000*d['mean']:.1f} | rms {1000*d['rms']:.1f} | max {1000*d['max']:.1f}",
            f"  Relative-pose error  [mm]     : mean {1000*res['rel_pose_err_m_motion']['mean']:.1f} | max {1000*res['rel_pose_err_m_motion']['max']:.1f}",
            f"  Tracking lag (path alignment) : {res['tracking_lag_ms']:.1f} ms (camera latency {res['camera_latency_ms']:.0f} ms)",
            f"  Joint-limit hits (steps)      : A {res['joint_limit_hits_steps']['A']} | B {res['joint_limit_hits_steps']['B']}",
            f"  Joint-limit violations        : A {res['joint_limit_violations_steps']['A']} | B {res['joint_limit_violations_steps']['B']}",
            f"  B soft-limit clamps           : {res['soft_limit_clamps_B']}",
            f"  Min clearance arm-arm         : {1000*res['min_clearance_arm_arm_m']:.0f} mm",
            f"  Min clearance arm-table (trk) : {1000*res['min_clearance_arm_table_m_tracking']:.0f} mm"
            f"   (overall incl. grasp: {1000*res['min_clearance_arm_table_m_overall']:.0f} mm)",
            "=" * 66,
        ]
        return "\n".join(L)


def pattern_path_error(csv_path, cfg):
    """
    Precision of Robot A's executed motion: deviation of the TRUE object path
    from the ideal pattern (circle / figure-eight, each with the in/out sine
    along the plane normal), using the same phase law as robot_a.py.
    The 240 Hz log is time-aligned to the reference within +-2 steps (the log
    is sampled after each physics step, i.e. up to one step after the command).
    Returns {pattern: {"mean_mm", "max_mm", "perp_amp_mm"}}; perp_amp_mm is the
    half peak-to-peak motion along the plane normal (~0 for flat curves).
    """
    from . import patterns
    mc = cfg.motion
    C = np.array(mc.hold_point)
    rows = list(csv.DictReader(open(csv_path)))
    t = np.array([float(r["t"]) for r in rows])
    ph = np.array([r["phase_A"] for r in rows])
    O = np.array([[float(r["obj_" + a]) for a in "xyz"] for r in rows])
    dt = t[1] - t[0]

    def ref(kind, tau, T):
        return patterns.position(mc, kind, tau, T)

    out = {}
    for name, kind, T in (("CIRCLE", "circle", mc.circle_period_s),
                          ("LISSAJOUS", "lissajous", mc.lissajous_period_s),
                          ("SINE", "sine", mc.sine_period_s)):
        idx = np.where(ph == name)[0]
        if idx.size == 0:
            continue
        best = None
        for k in range(-2, 3):
            t0 = t[idx[0]] - dt + k * dt
            E = np.array([O[i] - ref(kind, t[i] - t0, T) for i in idx])
            n = np.linalg.norm(E, axis=1)
            if best is None or n.mean() < best[0]:
                best = (n.mean(), n.max())
        amp = 0.5 * (O[idx, 0].max() - O[idx, 0].min())
        out[name] = {"mean_mm": 1000 * best[0], "max_mm": 1000 * best[1], "perp_amp_mm": 1000 * amp}
    return out
