"""
Robot B perception: colour-blob marker detection on the RGB-D frame and a
constant-velocity Kalman filter that fuses (delayed) detections and predicts
the object position to the *current* control time (latency compensation).

Everything here consumes only CameraFrame objects (Robot B's own sensor).
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Detection:
    t: float                  # capture time
    u: float                  # centroid column [px]
    v: float                  # centroid row [px]
    z_front: float            # median depth of the visible face [m]
    area: float               # blob area [px^2]
    p_cam: np.ndarray         # object centre in camera optical frame [m]
    p_world: np.ndarray       # object centre in world [m]
    range_m: float
    truncated: bool           # blob touches the image border


class MarkerDetector:
    """HSV threshold on the saturated orange marker colour + hole filling."""

    def __init__(self, cam, object_size, min_area=20):
        self.cam = cam
        self.half = object_size / 2
        self.min_area = min_area
        self.lo1, self.hi1 = np.array([0, 140, 70]), np.array([22, 255, 255])
        self.lo2, self.hi2 = np.array([172, 140, 70]), np.array([180, 255, 255])
        self.k3 = np.ones((3, 3), np.uint8)

    def detect(self, f) -> Optional[Detection]:
        hsv = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.lo1, self.hi1) | cv2.inRange(hsv, self.lo2, self.hi2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k3)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < self.min_area:
            return None
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c], -1, 255, -1)       # fill marker holes
        M = cv2.moments(filled, binaryImage=True)
        if M["m00"] <= 0:
            return None
        u, v = M["m10"] / M["m00"], M["m01"] / M["m00"]
        inner = cv2.erode(filled, self.k3)
        d = f.depth[(inner if inner.any() else filled) > 0]
        z = float(np.median(d))
        cam = self.cam
        X, Y = (u - cam.cx) * z / cam.fx, (v - cam.cy) * z / cam.fy
        front = np.array([X, Y, z])
        centre = front + self.half * front / np.linalg.norm(front)  # visible face -> centre
        x, y, w, h = cv2.boundingRect(c)
        trunc = x <= 0 or y <= 0 or x + w >= cam.W or y + h >= cam.H
        return Detection(f.t_capture, u, v, z, area, centre,
                         f.cam_pos + f.cam_R @ centre, float(np.linalg.norm(centre)), trunc)


class ConstantVelocityKF:
    """3-D constant-velocity KF, state [p, v] (world frame), white-accel noise."""

    def __init__(self, q_accel):
        self.q = q_accel
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.t = None

    @property
    def initialized(self):
        return self.t is not None

    def reset(self, t, p):
        self.x[:3], self.x[3:] = p, 0.0
        self.P = np.diag([1e-4] * 3 + [0.05] * 3)
        self.t = t

    def _predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        q = self.q
        Q = np.block([[dt ** 3 / 3 * q * np.eye(3), dt ** 2 / 2 * q * np.eye(3)],
                      [dt ** 2 / 2 * q * np.eye(3), dt * q * np.eye(3)]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, t, z, sigma):
        self._predict(t)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + sigma ** 2 * np.eye(3)
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P

    def extrapolate(self, t):
        """Predicted position / velocity at time t (>= last update time)."""
        dt = max(t - self.t, 0.0)
        return self.x[:3] + dt * self.x[3:], self.x[3:].copy()
