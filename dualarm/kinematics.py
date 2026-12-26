"""
Rotation helpers, arm kinematic access and the damped-least-squares (DLS)
resolved-rate solver shared by both robots.

Every function here works in the WORLD frame. Jacobians come from
pybullet.calculateJacobian evaluated at the robot's *own measured* joint
state, so each controller only uses its own proprioception.
"""
import math
import numpy as np
import pybullet as p


# ----------------------------------------------------------------- rotations
def quat_to_mat(q):
    return np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)


def mat_to_quat(R):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


def rotvec_from_mat(R):
    """Log map SO(3) -> axis*angle (world-frame rotation vector)."""
    c = (np.trace(R) - 1.0) / 2.0
    ang = math.acos(max(-1.0, min(1.0, c)))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-6:
        return 0.5 * v
    if ang > math.pi - 1e-4:            # near pi: pick axis from diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        k = int(np.argmax(ax))
        for i in range(3):
            if i != k:
                ax[i] = math.copysign(ax[i], R[k, i] + R[i, k])
        return ang * ax / np.linalg.norm(ax)
    return ang / (2 * math.sin(ang)) * v


def orientation_error(R_des, R):
    """World-frame rotation vector taking R to R_des."""
    return rotvec_from_mat(R_des @ R.T)


def look_at_rotation(z_fwd, up):
    """Camera-style frame: z forward, x = z x up (right), y = z x x (down)."""
    z = z_fwd / np.linalg.norm(z_fwd)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def minjerk(s):
    """Quintic min-jerk time scaling, s in [0,1] -> [0,1], zero vel/acc at ends."""
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


# ---------------------------------------------------------------- arm model
class ArmModel:
    """Thin proprioceptive interface to ONE robot body (its own joints only)."""

    def __init__(self, body, arm_joints, ee_link):
        self.body = body
        self.joints = list(arm_joints)
        self.ee = ee_link
        n = p.getNumJoints(body)
        self.movable = [j for j in range(n)
                        if p.getJointInfo(body, j)[2] != p.JOINT_FIXED]
        self.cols = [self.movable.index(j) for j in self.joints]
        info = [p.getJointInfo(body, j) for j in self.joints]
        self.lower = np.array([i[8] for i in info])
        self.upper = np.array([i[9] for i in info])
        self.effort = np.array([max(i[10], 50.0) for i in info])
        self.vmax = np.array([i[11] if i[11] > 0 else 2.0 for i in info])
        self.n = len(self.joints)
        # The robot's own (fixed) mounting pose: known to its own controller.
        bp, bq = p.getBasePositionAndOrientation(body)
        self.base_pos, self.base_R = np.array(bp), quat_to_mat(bq)

    def joint_state(self):
        st = p.getJointStates(self.body, self.joints)
        return np.array([s[0] for s in st]), np.array([s[1] for s in st])

    def link_pose(self, link):
        ls = p.getLinkState(self.body, link, computeForwardKinematics=1)
        return np.array(ls[4]), quat_to_mat(ls[5])

    def ee_pose(self):
        return self.link_pose(self.ee)

    def jacobian(self):
        """6 x n geometric Jacobian of the EE frame origin, world frame."""
        qa = [s[0] for s in p.getJointStates(self.body, self.movable)]
        z = [0.0] * len(qa)
        lin, ang = p.calculateJacobian(self.body, self.ee, [0, 0, 0], qa, z, z)
        # NOTE: PyBullet returns the Jacobian of a fixed-base robot expressed
        # in the robot BASE frame -> rotate into the world frame.
        Rb = self.base_R
        J = np.vstack([Rb @ np.array(lin), Rb @ np.array(ang)])
        return J[:, self.cols]

    def reset(self, q):
        for j, v in zip(self.joints, q):
            p.resetJointState(self.body, j, float(v))


def dls_velocity(J, v_task, damping=0.05, w0=0.03, qd_null=None):
    """
    Damped least-squares inverse with manipulability-adaptive damping and
    optional null-space projection (redundancy resolution).

        qd = J# v + (I - J# J) qd_null,   J# = J^T (J J^T + lam^2 I)^-1
        lam^2 = damping^2 * (1 - w/w0)^2  if w < w0 else ~0
    """
    m, n = J.shape
    JJt = J @ J.T
    w = math.sqrt(max(np.linalg.det(JJt), 0.0))
    lam2 = (damping ** 2) * (1 - w / w0) ** 2 if w < w0 else 1e-6
    Jp = J.T @ np.linalg.inv(JJt + lam2 * np.eye(m))
    qd = Jp @ v_task
    if qd_null is not None:
        qd = qd + (np.eye(n) - Jp @ J) @ qd_null
    return qd, w


def scale_to_limits(qd, vmax):
    """Uniformly scale a joint velocity so every |qd_i| <= vmax_i (keeps direction)."""
    r = np.max(np.abs(qd) / vmax)
    return qd / r if r > 1.0 else qd


def solve_ik_offline(arm, pos, R, q_seed, iters=1500, tol=1e-5, posture=None):
    """
    Setup-time IK (used only to compute home poses before t = 0): iterate
    DLS steps on the body itself via resetJointState.
    """
    q = np.array(q_seed, float)
    posture = q.copy() if posture is None else np.asarray(posture)
    for _ in range(iters):
        arm.reset(q)
        p_cur, R_cur = arm.ee_pose()
        e = np.concatenate([pos - p_cur, orientation_error(R, R_cur)])
        if np.linalg.norm(e) < tol:
            break
        J = arm.jacobian()
        dq, _ = dls_velocity(J, e, damping=0.02, w0=0.02,
                             qd_null=0.1 * (posture - q))
        step = np.max(np.abs(dq))
        if step > 0.05:                  # small steps: stay on the seed branch
            dq *= 0.05 / step
        q = np.clip(q + dq, arm.lower + 0.02, arm.upper - 0.02)
    arm.reset(q)
    return q, float(np.linalg.norm(e))
