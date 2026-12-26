"""
MP4 recorder: third-person overview (Figure-1 viewpoint) rendered offscreen,
with the vertical reference plane and the object's path overlaid, plus an
inset of Robot B's camera view (with its detection) and a status HUD.
Works in DIRECT (headless) and GUI modes.
"""
import cv2
import numpy as np
import pybullet as p


class VideoRecorder:
    def __init__(self, path, cfg, width=960, height=540, fps=30):
        self.W, self.H, self.fps = width, height, fps
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        self.view = p.computeViewMatrix([0.35, -2.05, 1.75], [0.0, 0.0, 0.98], [0, 0, 1])
        self.proj = p.computeProjectionMatrixFOV(42, width / height, 0.05, 10)
        self.V = np.array(self.view).reshape(4, 4, order="F")
        self.P = np.array(self.proj).reshape(4, 4, order="F")
        x0, y0, z0 = cfg.motion.hold_point
        self.plane = np.array([[x0, y0 - 0.32, z0 - 0.26], [x0, y0 + 0.32, z0 - 0.26],
                               [x0, y0 + 0.32, z0 + 0.30], [x0, y0 - 0.32, z0 + 0.30]])
        self.mc = cfg.motion
        self.trail = []

    def _project(self, pts):
        pts = np.atleast_2d(pts)
        h = np.hstack([pts, np.ones((len(pts), 1))])
        clip = (self.P @ self.V @ h.T).T
        ndc = clip[:, :3] / clip[:, 3:4]
        u = (ndc[:, 0] + 1) / 2 * self.W
        v = (1 - ndc[:, 1]) / 2 * self.H
        return np.stack([u, v], 1).astype(np.int32)

    def frame(self, t, obj_pos, phase_a, state_b, cam_frame, det, err_px, depth_err):
        _, _, rgb, _, _ = p.getCameraImage(self.W, self.H, self.view, self.proj,
                                           renderer=p.ER_TINY_RENDERER,
                                           flags=p.ER_NO_SEGMENTATION_MASK,
                                           shadow=1, lightDirection=[-0.4, -0.6, 1.0])
        img = (np.frombuffer(bytes(rgb), np.uint8) if not isinstance(rgb, np.ndarray)
               else rgb.astype(np.uint8)).reshape(self.H, self.W, 4)[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # translucent vertical reference plane of motion
        poly = self._project(self.plane)
        over = img.copy()
        cv2.fillPoly(over, [poly], (90, 200, 120))
        img = cv2.addWeighted(over, 0.22, img, 0.78, 0)
        cv2.polylines(img, [poly], True, (60, 160, 80), 2, cv2.LINE_AA)

        self.add_trail(obj_pos, phase_a)
        for col, pts in self.trail:
            if len(pts) > 1:
                cv2.polylines(img, [self._project(np.array(pts))], False, col, 2, cv2.LINE_AA)

        # inset: Robot B camera
        if cam_frame is not None:
            ins = cv2.cvtColor(cam_frame.rgb, cv2.COLOR_RGB2BGR).copy()
            h, w = ins.shape[:2]
            cv2.drawMarker(ins, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
            if det is not None:
                cv2.circle(ins, (int(det.u), int(det.v)), 6, (0, 255, 0), 2)
            ins = cv2.resize(ins, (400, 300))
            cv2.rectangle(ins, (0, 0), (399, 299), (255, 255, 255), 2)
            cv2.putText(ins, "Robot B tip camera", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            img[self.H - 310:self.H - 10, self.W - 410:self.W - 10] = ins

        hud = [f"t = {t:5.2f} s", f"Robot A : {phase_a}", f"Robot B : {state_b}"]
        if np.isfinite(err_px):
            hud += [f"centering err : {err_px:5.1f} px", f"depth err     : {1000 * depth_err:+6.1f} mm"]
        cv2.rectangle(img, (10, 10), (330, 30 + 26 * len(hud)), (30, 30, 30), -1)
        for i, s in enumerate(hud):
            cv2.putText(img, s, (20, 36 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "Robot A (UR5, 6-DoF)", (60, self.H - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "Robot B (Panda, 7-DoF)", (self.W // 2 + 60, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
        self.writer.write(img)

    def add_trail(self, obj_pos, phase_a):
        """Object trail, one colour per pattern: circle red, figure-eight orange, sine magenta."""
        if phase_a in ("HOME", "APPROACH", "DESCEND", "GRASP"):
            return
        col = ((200, 40, 200) if phase_a.startswith("SINE") else
               (0, 140, 255) if phase_a == "LISSAJOUS" else (40, 40, 230))
        if not self.trail or self.trail[-1][0] != col:
            self.trail.append((col, [self.trail[-1][1][-1]] if self.trail else []))
        self.trail[-1][1].append(np.asarray(obj_pos, float))

    def close(self):
        self.writer.release()
