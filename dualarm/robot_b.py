"""
Robot B (decentralized follower): Franka Panda 7-DoF with a tip camera.

STRICT DECENTRALIZATION: the constructor receives only Robot B's own body id
(for its own encoders / kinematics) and configuration. `update()` receives
only CameraFrame objects coming out of its camera channel. There is no
reference to Robot A, to the object body or to any ground-truth pose.

State machine
-------------
  WAIT    parked at home, watching; acquire after N consecutive detections
          inside the tracking range                        -> TRACK
  TRACK   visual servoing on every control tick (240 Hz)
          no detection for coast_timeout                   -> COAST
          object still for freeze_still_s (after motion)   -> FROZEN
  COAST   keep servoing on the KF prediction (velocity decays);
          detection again                                  -> TRACK
          no detection for lost_timeout                    -> HOLD
  HOLD    hold the last pose, wait for re-acquisition      -> TRACK
  FROZEN  hold the last safe pose (end of task); resumes TRACK if the object
          starts moving again

Camera -> 7-DoF tracking loop (each 240 Hz tick)
------------------------------------------------
  1. new frames -> MarkerDetector -> object centre in world (using the camera
     pose stamped at capture time) -> gated Kalman update at t_capture.
  2. KF extrapolates the object to t_now (latency compensation): p_o, v_o.
  3. Desired camera pose (relative-pose goal, defined in B's base frame):
        p_des = p_o + d * b          (b = unit vector from object back to B)
        R_des = look-at(p_o - p_cam) (keeps the object centred even while the
                                       position is still converging)
  4. Task twist  v = ff * v_o + Kp (p_des - p_cam),  w = Ko * log(R_des R^T)
  5. Joint space: qd = J# v + (I - J# J) qd_0       (DLS, adaptive damping)
        qd_0 = posture attraction + joint-limit repulsion  (redundancy)
  6. Uniform scaling to joint velocity limits, soft-limit clamp, motor command.
"""
import numpy as np
import pybullet as p

from .camera import CAM_LINK
from .kinematics import (ArmModel, dls_velocity, scale_to_limits, orientation_error,
                         look_at_rotation, solve_ik_offline)
from .perception import MarkerDetector, ConstantVelocityKF

ARM_JOINTS = list(range(7))
HOME_SEED = [0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.785]


class RobotB:
    def __init__(self, body, camera, cfg):
        self.body = body
        self.cam = camera
        self.fc = cfg.follower
        self.dt = 1.0 / cfg.sim.physics_hz
        self.arm = ArmModel(body, ARM_JOINTS, CAM_LINK)
        Rb = self.arm.base_R
        base_origin = np.array(p.getLinkState(body, 0)[4]) - Rb @ np.array([0, 0, 0.333])
        self.base_origin = base_origin
        self.fwd = Rb[:, 0]                  # B base +x (towards the shared zone)
        self.up = Rb[:, 2]
        self.back = -self.fwd                # object -> camera direction

        # ---- home pose (setup-time IK on B's own model) ----
        home_pos = base_origin + Rb @ np.array(self.fc.home_cam_pos_base)
        R_home = look_at_rotation(self.fwd, self.up)
        q_home, err = solve_ik_offline(self.arm, home_pos, R_home, HOME_SEED)
        assert err < 1e-3, f"Robot B home IK failed ({err})"
        self.q_home = q_home
        self.q_cmd = q_home.copy()
        self.qd_cmd = np.zeros(7)
        self.lo_soft = self.arm.lower + self.fc.soft_margin_rad
        self.hi_soft = self.arm.upper - self.fc.soft_margin_rad
        # workspace box for the camera, in B's base frame (safety)
        self.ws_lo = np.array([0.25, -0.45, 0.15])
        self.ws_hi = np.array([0.78, 0.45, 0.80])

        self.detector = MarkerDetector(camera, cfg.scene.object_size)
        self.kf = ConstantVelocityKF(self.fc.kf_q_accel)
        self.max_range = cfg.camera.max_range_m

        self.state = "WAIT"
        self.consecutive = 0
        self.last_seen = -1e9
        self.still_since = None
        self.motion_seen = False
        self.last_det = None
        self.last_frame = None
        self.frames_rx = 0
        self.soft_limit_hits = 0
        self.t_acquired = None
        self.manip = 0.0
        self.v_lp = np.zeros(3)

    # ------------------------------------------------------------- sensing
    def _process(self, frames):
        for f in frames:
            self.frames_rx += 1
            self.last_frame = f
            det = self.detector.detect(f)
            self.last_det = det
            if det is None:
                self.consecutive = 0
                continue
            if self.state == "WAIT":
                if det.range_m <= self.max_range:
                    self.consecutive += 1
                    if self.consecutive >= self.fc.acquire_frames:
                        self.kf.reset(det.t, det.p_world)
                        self.state, self.t_acquired = "TRACK", det.t
                        self.last_seen = det.t
                else:
                    self.consecutive = 0
                continue
            if self.state == "HOLD" or not self.kf.initialized:
                self.kf.reset(det.t, det.p_world)
                self.state = "TRACK"
                self.last_seen = det.t
                continue
            pred, _ = self.kf.extrapolate(det.t)
            if np.linalg.norm(det.p_world - pred) > self.fc.gate_m:
                continue                                  # outlier: reject
            sigma = 0.003 + 0.01 * det.z_front ** 2 + (0.01 if det.truncated else 0.0)
            self.kf.update(det.t, det.p_world, sigma)
            self.last_seen = det.t

    # ------------------------------------------------------------- control
    def update(self, t, frames):
        self._process(frames)
        q, _ = self.arm.joint_state()

        if self.state in ("TRACK", "COAST", "FROZEN"):
            since = t - self.last_seen
            if self.state == "TRACK" and since > self.fc.coast_timeout_s:
                self.state = "COAST"
            elif self.state == "COAST" and since <= self.fc.coast_timeout_s:
                self.state = "TRACK"
            elif self.state == "COAST" and since > self.fc.lost_timeout_s:
                self.state = "HOLD"

        if self.state in ("TRACK", "COAST", "FROZEN"):
            p_o, v_o = self.kf.extrapolate(t)
            # low-passed velocity (tau = 0.4 s) for the motion / stillness test
            self.v_lp += (self.dt / 0.4) * (v_o - self.v_lp)
            speed = float(np.linalg.norm(self.v_lp))
            self._freeze_logic(t, speed)
            if self.state == "COAST":            # decay the velocity guess
                since = t - self.last_seen
                v_o = v_o * np.exp(-since / 0.3)
                p_o = self.kf.x[:3] + v_o * 0.3 * (1 - np.exp(-since / 0.3))
            if self.state != "FROZEN":
                self._servo(t, q, p_o, v_o)
        else:
            self.qd_cmd[:] = 0.0                  # WAIT / HOLD: keep q_cmd

        self._send()

    def _freeze_logic(self, t, speed):
        if speed > self.fc.motion_seen_speed:
            self.motion_seen = True
        if self.state == "FROZEN":
            if speed > 3 * self.fc.freeze_speed and t - self.last_seen < 0.1:
                self.state, self.still_since = "TRACK", None
            return
        if self.motion_seen and self.state == "TRACK" and speed < self.fc.freeze_speed:
            if self.still_since is None:
                self.still_since = t
            elif t - self.still_since > self.fc.freeze_still_s:
                self.state = "FROZEN"
                self.q_cmd, _ = self.arm.joint_state()
                self.qd_cmd[:] = 0.0
        else:
            self.still_since = None

    def _servo(self, t, q, p_o, v_o):
        fc = self.fc
        p_c, R_c = self.arm.ee_pose()
        Rb = self.arm.base_R

        # desired relative pose (B-frame definition), with safety limits
        p_des = p_o + fc.standoff_m * self.back
        p_des_b = np.clip(Rb.T @ (p_des - self.base_origin), self.ws_lo, self.ws_hi)
        p_des = self.base_origin + Rb @ p_des_b
        to_obj = p_o - p_des
        if np.linalg.norm(to_obj) < fc.min_standoff_m:
            p_des = p_o - fc.min_standoff_m * to_obj / np.linalg.norm(to_obj)

        look = p_o - p_c
        R_des = look_at_rotation(look, self.up) if np.linalg.norm(look) > 0.05 else R_c

        v = fc.ff_gain * v_o + fc.kp_pos * (p_des - p_c)
        nv = np.linalg.norm(v)
        if nv > fc.v_max:
            v *= fc.v_max / nv
        w = fc.kp_ori * orientation_error(R_des, R_c)
        nw = np.linalg.norm(w)
        if nw > fc.w_max:
            w *= fc.w_max / nw

        # redundancy: posture attraction + joint-limit repulsion (null space)
        mid = 0.5 * (self.arm.lower + self.arm.upper)
        half = 0.5 * (self.arm.upper - self.arm.lower)
        rho = (q - mid) / half
        repel = -fc.limit_gain * np.where(np.abs(rho) > 0.8, (np.abs(rho) - 0.8) / 0.2 * np.sign(rho), 0.0)
        qd0 = fc.null_gain * (self.q_home - q) + repel

        J = self.arm.jacobian()
        qd, self.manip = dls_velocity(J, np.concatenate([v, w]), fc.damping, fc.manip_threshold, qd0)
        qd = scale_to_limits(qd, fc.qd_scale * self.arm.vmax)
        # Integrate the joint command (not q_meas + qd*dt): the motor's position
        # term then only corrects tracking error instead of adding a velocity
        # bias on top of the velocity target. Re-anchor if it drifts away.
        base = self.q_cmd if np.max(np.abs(self.q_cmd - q)) < 0.05 else q
        q_next = base + qd * self.dt
        clipped = np.clip(q_next, self.lo_soft, self.hi_soft)
        if np.any(clipped != q_next):
            self.soft_limit_hits += 1
            qd = (clipped - base) / self.dt
        self.q_cmd, self.qd_cmd = clipped, qd

    def _send(self):
        p.setJointMotorControlArray(self.body, ARM_JOINTS, p.POSITION_CONTROL,
                                    targetPositions=self.q_cmd.tolist(),
                                    targetVelocities=self.qd_cmd.tolist(),
                                    forces=(self.arm.effort * 2).tolist(),
                                    positionGains=[0.4] * 7, velocityGains=[1.0] * 7)

    # ---------------------------------------------------- diagnostics only
    def estimate(self, t):
        if not self.kf.initialized:
            return None
        return self.kf.extrapolate(t)[0]
