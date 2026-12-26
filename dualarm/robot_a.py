"""
Robot A (leader / mover): UR5 + parallel gripper.

Robot A owns its plan: it knows where the object starts on its own table
(its own world model; it does NOT use Robot B's camera) and runs a
time-indexed sequence of Cartesian segments:

  HOME -> APPROACH -> DESCEND -> GRASP -> LIFT -> TRANSFER -> HOLD
       -> CIRCLE_LEADIN -> CIRCLE -> CIRCLE_LEADOUT -> LISSAJOUS
       -> SINE_LEADIN -> SINE -> SINE_LEADOUT -> RETURN -> FINAL_HOLD -> DONE

Every segment produces a TCP reference pose (world frame). It is tracked at
240 Hz with resolved-rate control (feed-forward reference velocity +
proportional pose error, DLS inverse), i.e. joint-space commands.

Motion pattern (in the vertical plane x = x0, centre C = (x0, y0, z0)):
  circle    : y = r cos(th),        z = r sin(th)
  lissajous : y = a sin(th),        z = b sin(2 th)        (figure-eight)
  sine      : x = A sin(n th), z = L - 2L th/2pi  (a sine wave perpendicular
              to the plane, swept top -> bottom; separate phase by default)
  th(t): constant angular speed with short raised-cosine ramp-in / ramp-out
  (see patterns.py), so the circle runs at constant speed, the sine has a
  regular period and every pattern starts/ends at C with zero velocity.
"""
import math
import numpy as np
import pybullet as p

from . import patterns
from .kinematics import (ArmModel, dls_velocity, scale_to_limits, minjerk,
                         mat_to_quat, quat_to_mat, slerp, orientation_error,
                         solve_ik_offline)

# TCP orientations (columns = tool x, y, z in world). Fingers close along y.
R_DOWN = np.column_stack([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]).astype(float)
R_FWD = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]]).astype(float)  # tool z -> +x (towards B)

ARM_JOINTS = list(range(6))
FINGERS = [7, 8]
GRIPPER_BASE = 6
TCP = 9
HOME_SEED = [0, -1.57, 1.57, -1.57, -1.57, 0]


class Segment:
    def __init__(self, name, duration, pose_fn, gripper="open"):
        self.name, self.duration, self.pose_fn, self.gripper = name, duration, pose_fn, gripper


def _line(p0, p1, R0, R1, T):
    q0, q1 = mat_to_quat(R0), mat_to_quat(R1)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)

    def f(tau):
        s = minjerk(tau / T)
        return p0 + s * (p1 - p0), quat_to_mat(slerp(q0, q1, s))
    return f


def _hold(pos, R):
    pos = np.asarray(pos, float)
    return lambda tau: (pos, R)


class RobotA:
    def __init__(self, body, object_id, object_start, cfg):
        self.body = body
        self.obj = object_id             # used ONLY to simulate the physical grasp
        self.cfg = cfg
        self.lc = cfg.leader
        self.mc = cfg.motion
        self.arm = ArmModel(body, ARM_JOINTS, TCP)
        self.dt = 1.0 / cfg.sim.physics_hz

        # ---- home pose (setup-time IK) ----
        q_home, err = solve_ik_offline(self.arm, np.array(self.lc.home_tcp), R_DOWN, HOME_SEED)
        assert err < 1e-3, f"Robot A home IK failed ({err})"
        self.q_home = q_home
        self.q_cmd = q_home.copy()
        for j in FINGERS:
            p.resetJointState(body, j, self.lc.gripper_open)
        self.grip_cmd = self.lc.gripper_open
        self.constraint = None
        self.obj_in_tool = None          # object centre in TCP frame, set at grasp

        self.segments = self._build_plan(np.asarray(object_start, float))
        self.seg_idx, self.seg_t0 = 0, 0.0
        self.phase = self.segments[0].name
        self.done = False
        self.ref_pos, _ = self.arm.ee_pose()

    # ------------------------------------------------------------ planning
    def _build_plan(self, obj):
        mc = self.mc
        C = np.array(mc.hold_point)
        home = np.array(self.lc.home_tcp)
        pre = obj + [0, 0, 0.14]
        grasp = obj + [0, 0, 0.004]
        lift = obj + [0, 0, 0.17]
        S = []
        S.append(Segment("HOME", 1.0, _hold(home, R_DOWN)))
        S.append(Segment("APPROACH", 2.5, _line(home, pre, R_DOWN, R_DOWN, 2.5)))
        S.append(Segment("DESCEND", 1.6, _line(pre, grasp, R_DOWN, R_DOWN, 1.6)))
        S.append(Segment("GRASP", 0.9, _hold(grasp, R_DOWN), gripper="close"))
        S.append(Segment("LIFT", 1.3, _line(grasp, lift, R_DOWN, R_DOWN, 1.3), "close"))
        S.append(Segment("TRANSFER", 4.0, _line(lift, C, R_DOWN, R_FWD, 4.0), "close"))
        S.append(Segment("HOLD", mc.hold_before_s, _hold(C, R_FWD), "close"))

        r = mc.circle_radius
        start = C + [0, r, 0]
        S.append(Segment("CIRCLE_LEADIN", mc.lead_s, _line(C, start, R_FWD, R_FWD, mc.lead_s), "close"))
        S.append(Segment("CIRCLE", mc.circle_period_s, self._pattern(C, "circle", mc.circle_period_s), "close"))
        S.append(Segment("CIRCLE_LEADOUT", mc.lead_s, _line(start, C, R_FWD, R_FWD, mc.lead_s), "close"))
        S.append(Segment("LISSAJOUS", mc.lissajous_period_s,
                         self._pattern(C, "lissajous", mc.lissajous_period_s), "close"))
        if mc.perp_mode == "sequential":
            top, bot = C + [0, 0, mc.sine_travel], C - [0, 0, mc.sine_travel]
            S.append(Segment("SINE_LEADIN", mc.lead_s, _line(C, top, R_FWD, R_FWD, mc.lead_s), "close"))
            S.append(Segment("SINE", mc.sine_period_s,
                             self._pattern(C, "sine", mc.sine_period_s), "close"))
            S.append(Segment("SINE_LEADOUT", mc.lead_s, _line(bot, C, R_FWD, R_FWD, mc.lead_s), "close"))
        # Smooth ramp back to the centre from wherever the reference is
        S.append(Segment("RETURN", 1.5, None, "close"))
        S.append(Segment("FINAL_HOLD", mc.final_hold_s, _hold(C, R_FWD), "close"))
        return S

    def _pattern(self, C, kind, T):
        mc = self.mc

        def f(tau):
            return patterns.position(mc, kind, tau, T), R_FWD
        return f

    @property
    def pattern_names(self):
        return {"CIRCLE_LEADIN", "CIRCLE", "CIRCLE_LEADOUT", "LISSAJOUS",
                "SINE_LEADIN", "SINE", "SINE_LEADOUT", "RETURN"}

    # ------------------------------------------------------------- control
    def _reference(self, seg, tau):
        """
        Reference TCP pose. From TRANSFER onwards the plan describes the
        OBJECT CENTRE: once grasped, Robot A knows exactly where the object
        sits in its tool frame (it made the grasp), so the TCP target is
        p_tcp = p_obj_ref - R_ref @ obj_in_tool, blended in during TRANSFER.
        """
        if seg.pose_fn is None:       # RETURN: built lazily from current ref
            seg.pose_fn = _line(self.ref_pos, self.mc.hold_point, R_FWD, R_FWD, seg.duration)
        tau = min(max(tau, 0.0), seg.duration)
        p_ref, R_ref = seg.pose_fn(tau)
        p_obj_ref = p_ref
        if self.obj_in_tool is not None and seg.name not in ("HOME", "APPROACH", "DESCEND", "GRASP", "LIFT"):
            w = minjerk(tau / seg.duration) if seg.name == "TRANSFER" else 1.0
            p_ref = p_ref - w * (R_ref @ self.obj_in_tool)
        return p_ref, R_ref, p_obj_ref

    def update(self, t):
        if self.done:
            self._send()
            return
        seg = self.segments[self.seg_idx]
        tau = t - self.seg_t0
        if tau >= seg.duration:
            self._on_segment_end(seg)
            self.seg_idx += 1
            if self.seg_idx >= len(self.segments):
                self.done, self.phase = True, "DONE"
                self._send()
                return
            self.seg_t0 += seg.duration
            seg = self.segments[self.seg_idx]
            tau = t - self.seg_t0
            self.phase = seg.name

        h = 1e-3
        p_ref, R_ref, p_obj_ref = self._reference(seg, tau)
        p_nxt, R_nxt, _ = self._reference(seg, tau + h)
        v_ff = (p_nxt - p_ref) / h
        w_ff = orientation_error(R_nxt, R_ref) / h
        self.ref_pos = p_obj_ref

        q, _ = self.arm.joint_state()
        p_cur, R_cur = self.arm.ee_pose()
        v = np.concatenate([v_ff + self.lc.kp_pos * (p_ref - p_cur),
                            w_ff + self.lc.kp_ori * orientation_error(R_ref, R_cur)])
        qd, _ = dls_velocity(self.arm.jacobian(), v, self.lc.damping)
        qd = scale_to_limits(qd, self.lc.qd_scale * self.arm.vmax)
        base = self.q_cmd if np.max(np.abs(self.q_cmd - q)) < 0.05 else q   # integrated command
        self.q_cmd = np.clip(base + qd * self.dt, self.arm.lower, self.arm.upper)
        self._qd_cmd = qd

        self.grip_cmd = self.lc.gripper_closed if seg.gripper == "close" else self.lc.gripper_open
        if seg.name == "GRASP" and self.constraint is None and tau > 0.5 and self._fingers_in_contact():
            self._attach()
        self._send()

    def _on_segment_end(self, seg):
        if seg.name == "GRASP" and self.constraint is None:
            self._attach()            # fallback if contact was not confirmed

    def _send(self):
        qd = getattr(self, "_qd_cmd", np.zeros(6)) if not self.done else np.zeros(6)
        p.setJointMotorControlArray(self.body, ARM_JOINTS, p.POSITION_CONTROL,
                                    targetPositions=self.q_cmd.tolist(),
                                    targetVelocities=qd.tolist(),
                                    forces=(self.arm.effort * 2).tolist(),
                                    positionGains=[0.4] * 6, velocityGains=[1.0] * 6)
        p.setJointMotorControlArray(self.body, FINGERS, p.POSITION_CONTROL,
                                    targetPositions=[self.grip_cmd] * 2, forces=[30, 30])

    # ------------------------------------------------------------ grasping
    def _fingers_in_contact(self):
        c = [len(p.getContactPoints(self.body, self.obj, linkIndexA=f)) > 0 for f in FINGERS]
        return all(c)

    def _attach(self):
        """Rigidly attach the object to the gripper (stable simulated grasp)."""
        gp, gq = p.getLinkState(self.body, GRIPPER_BASE, computeForwardKinematics=1)[4:6]
        op, oq = p.getBasePositionAndOrientation(self.obj)
        inv_p, inv_q = p.invertTransform(gp, gq)
        rel_p, rel_q = p.multiplyTransforms(inv_p, inv_q, op, oq)
        self.constraint = p.createConstraint(self.body, GRIPPER_BASE, self.obj, -1,
                                             p.JOINT_FIXED, [0, 0, 0], rel_p, [0, 0, 0], rel_q)
        p.changeConstraint(self.constraint, maxForce=500)
        tp, tq = p.getLinkState(self.body, TCP, computeForwardKinematics=1)[4:6]
        ti_p, ti_q = p.invertTransform(tp, tq)
        self.obj_in_tool = np.array(p.multiplyTransforms(ti_p, ti_q, op, oq)[0])
        for link in [GRIPPER_BASE] + FINGERS:
            p.setCollisionFilterPair(self.body, self.obj, link, -1, 0)
