"""
Robot B's end-effector RGB-D camera (sensor simulation) and the transport
channel between the camera and Robot B's controller (latency, random frame
loss, blackout windows).

The camera pose is read from Robot B's OWN forward kinematics (link
`camera_optical`) and stamped on every frame, as a real robot would do with
its encoder readings at exposure time.

Pinhole intrinsics (pixels):  fx = fy = (H/2) / tan(fov_v/2), cx = W/2, cy = H/2
Depth buffer -> metric z along the optical axis:
    z = far*near / (far - (far - near) * d)
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pybullet as p

from .kinematics import quat_to_mat

CAM_LINK = 9   # Panda+camera: link index of `camera_optical`


def _as_u8(x):
    return x.astype(np.uint8, copy=False).ravel() if isinstance(x, np.ndarray) else np.frombuffer(bytes(x), np.uint8)


def _as_f32(x):
    import array
    return x.astype(np.float32, copy=False).ravel() if isinstance(x, np.ndarray) else \
        np.frombuffer(array.array("f", x), np.float32)


@dataclass
class CameraFrame:
    seq: int
    t_capture: float          # simulation time at exposure [s]
    rgb: np.ndarray           # (H, W, 3) uint8
    depth: np.ndarray         # (H, W) float32, metres along optical axis
    cam_pos: np.ndarray       # camera origin in world, from B's own FK
    cam_R: np.ndarray         # camera axes in world (columns x right, y down, z fwd)


class TipCamera:
    def __init__(self, body, cfg, rng):
        self.body, self.c, self.rng = body, cfg, rng
        self.W, self.H = cfg.width, cfg.height
        self.fx = self.fy = (self.H / 2) / math.tan(math.radians(cfg.fov_v_deg) / 2)
        self.cx, self.cy = self.W / 2, self.H / 2
        self.proj = p.computeProjectionMatrixFOV(cfg.fov_v_deg, self.W / self.H, cfg.near, cfg.far)
        self.seq = 0

    def pose(self):
        ls = p.getLinkState(self.body, CAM_LINK, computeForwardKinematics=1)
        return np.array(ls[4]), quat_to_mat(ls[5])

    def view_matrix(self, pos, R):
        return p.computeViewMatrix(pos.tolist(), (pos + R[:, 2]).tolist(), (-R[:, 1]).tolist())

    def capture(self, t):
        pos, R = self.pose()
        _, _, rgb, dep, _ = p.getCameraImage(
            self.W, self.H, self.view_matrix(pos, R), self.proj,
            renderer=p.ER_TINY_RENDERER, flags=p.ER_NO_SEGMENTATION_MASK,
            lightDirection=[-0.4, -0.6, 1.0])
        # pybullet may return plain tuples (built without numpy): bytes()/array() convert them ~4x faster
        rgb = _as_u8(rgb).reshape(self.H, self.W, 4)[:, :, :3].copy()
        zb = _as_f32(dep).reshape(self.H, self.W)
        n, f = self.c.near, self.c.far
        depth = (f * n / (f - (f - n) * zb)).astype(np.float32)
        if self.c.depth_noise_m > 0:
            depth += self.rng.normal(0, self.c.depth_noise_m, depth.shape).astype(np.float32)
        self.seq += 1
        return CameraFrame(self.seq, t, rgb, depth, pos, R)


class LatencyChannel:
    """FIFO with fixed delay, random drops and scheduled blackouts."""

    def __init__(self, cfg, rng):
        self.c, self.rng = cfg, rng
        self.q = deque()
        self.sent = self.dropped = 0

    def push(self, frame):
        self.sent += 1
        t = frame.t_capture
        if any(a <= t < b for a, b in self.c.blackouts) or self.rng.random() < self.c.dropout_prob:
            self.dropped += 1
            return
        self.q.append((t + self.c.latency_s, frame))

    def receive(self, t_now):
        out = []
        while self.q and self.q[0][0] <= t_now + 1e-9:
            out.append(self.q.popleft()[1])
        return out
