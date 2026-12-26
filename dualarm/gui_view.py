"""
GUI-only visual aids. PyBullet debug lines are drawn in the GUI window but are
NOT rendered into Robot B's camera images, so none of this can influence
Robot B: it only ever sees its own camera frames.

Drawn live, all from the simulation state (nothing pre-scripted):
  red / orange / magenta
              actual 3-D path of the cube: circle (red) and figure-eight
              (orange) lie flat on the plane; the sine (magenta) crosses the
              plane +-4 cm in/out while sweeping top -> bottom (press 3).
  grey        the same path projected onto the plane x = x0.
  dark blue   actual 3-D path of Robot B's tip camera (in front of Robot B).
  yellow      live line of sight from Robot B's camera to where Robot B
              ESTIMATES the cube is (its own detection + Kalman filter).
  green grid  the vertical reference plane x = x0, black cross = hold point C.
  light blue  (only with --show-ideal) the commanded ideal patterns.

Keyboard (click the 3-D view first):
  arrow keys  pan                       + / -  zoom
  1 overview  2 plane face-on  3 side (shows the in/out sine)  4 top  0 reset
  f           toggle: view follows the cube
Mouse: Ctrl + left-drag rotate, Ctrl + middle-drag pan, wheel zoom.
"""
import math

import numpy as np
import pybullet as p

from . import patterns

PATTERN_PHASES = ("CIRCLE_LEADIN", "CIRCLE", "CIRCLE_LEADOUT", "LISSAJOUS",
                  "SINE_LEADIN", "SINE", "SINE_LEADOUT", "RETURN")
TRACKING = ("TRACK", "COAST", "FROZEN")

VIEWS = {   # key: (distance, yaw, pitch, target or None = hold point)
    "1": (2.3, 12.0, -20.0, (0.0, 0.0, 0.95)),
    "2": (2.2, 90.0, -15.0, None),   # from Robot B's side, over its arm: plane ~face-on
    "3": (1.1, 0.0, -2.0, None),     # looking along +y: plane edge-on, shows the x sine
    "4": (1.6, 90.0, -89.0, None),   # top view
}


def ideal_pattern(mc, kind, n=240):
    T = patterns.period(mc, kind)
    return [patterns.position(mc, kind, T * i / n, T) for i in range(n + 1)]


def draw_guides(cfg, show_ideal=False):
    mc = cfg.motion
    x0, y0, z0 = mc.hold_point
    hy, zlo, zhi, step = 0.30, z0 - 0.24, z0 + 0.24, 0.06
    green, grid = [0.1, 0.65, 0.25], [0.55, 0.85, 0.6]
    for y in np.arange(y0 - hy, y0 + hy + 1e-6, step):
        p.addUserDebugLine([x0, y, zlo], [x0, y, zhi], grid, 1)
    for z in np.arange(zlo, zhi + 1e-6, step):
        p.addUserDebugLine([x0, y0 - hy, z], [x0, y0 + hy, z], grid, 1)
    c = [(x0, y0 - hy, zlo), (x0, y0 + hy, zlo), (x0, y0 + hy, zhi), (x0, y0 - hy, zhi)]
    for i in range(4):
        p.addUserDebugLine(c[i], c[(i + 1) % 4], green, 3)
    p.addUserDebugText("vertical reference plane", [x0, y0 - hy, zhi + 0.03], green, 1.1)
    for d in np.eye(3) * 0.02:
        p.addUserDebugLine(list(np.array(mc.hold_point) - d), list(np.array(mc.hold_point) + d), [0, 0, 0], 2)
    if show_ideal:
        kinds = (("circle", 120), ("lissajous", 160)) + ((("sine", 120),) if mc.perp_mode == "sequential" else ())
        for kind, n in kinds:
            pts = ideal_pattern(mc, kind, n)
            for a, b in zip(pts[:-1], pts[1:]):
                p.addUserDebugLine(list(a), list(b), [0.35, 0.6, 1.0], 1)
    p.addUserDebugText("cube path: red circle, orange figure-eight, magenta sine", [x0, y0 - hy, zlo - 0.05],
                       [0.15, 0.15, 0.15], 1.0)
    p.addUserDebugText("dark blue: Robot B camera   yellow: B line of sight", [x0, y0 - hy, zlo - 0.10],
                       [0.15, 0.15, 0.15], 1.0)


class Traces:
    """Live traces built only from the simulation state, every `every` steps."""

    def __init__(self, cfg, every=8):
        self.every = every
        self.x0 = cfg.motion.hold_point[0]
        self.mc = cfg.motion
        self.prev = None
        self.sight = None

    def update(self, step, row):
        if step % self.every:
            return
        o = [row["obj_x"], row["obj_y"], row["obj_z"]]
        c = [row["cam_x"], row["cam_y"], row["cam_z"]]

        # line of sight: B camera -> B's own estimate of the cube (perception output)
        if row["state_B"] in TRACKING and row["est_x"] not in ("", None):
            e = [row["est_x"], row["est_y"], row["est_z"]]
            kw = {"replaceItemUniqueId": self.sight} if self.sight is not None else {}
            self.sight = p.addUserDebugLine(c, e, [0.95, 0.8, 0.0], 2, **kw)

        if row["phase_A"] not in PATTERN_PHASES:
            self.prev = None
            return
        proj = [self.x0, o[1], o[2]]
        if self.prev is not None:
            po, pc, pp = self.prev
            ph = row["phase_A"]
            col = ([0.8, 0.1, 0.8] if ph.startswith("SINE") else
                   [1.0, 0.5, 0.0] if ph == "LISSAJOUS" else [0.9, 0.1, 0.1])
            p.addUserDebugLine(po, o, col, 3)                    # cube, 3-D
            p.addUserDebugLine(pp, proj, [0.55, 0.55, 0.55], 1)  # cube, projected on the plane
            p.addUserDebugLine(pc, c, [0.05, 0.1, 0.55], 2)      # Robot B camera, 3-D
        self.prev = (o, c, proj)


class CameraKeys:
    def __init__(self, cfg):
        self.default_target = tuple(cfg.motion.hold_point)
        self.follow = False
        self.set_view("1")

    def set_view(self, key):
        d, yaw, pitch, tgt = VIEWS[key]
        p.resetDebugVisualizerCamera(d, yaw, pitch, list(tgt or self.default_target))

    def poll(self, row=None):
        keys = p.getKeyboardEvents()
        cam = p.getDebugVisualizerCamera()
        yaw, pitch, dist, tgt = cam[8], cam[9], cam[10], np.array(cam[11])
        if keys.get(ord("f"), 0) & p.KEY_WAS_TRIGGERED:
            self.follow = not self.follow
            print(f"[gui] follow cube: {'on' if self.follow else 'off'}")
        for k, view in (("1", "1"), ("2", "2"), ("3", "3"), ("4", "4"), ("0", "1")):
            if keys.get(ord(k), 0) & p.KEY_WAS_TRIGGERED:
                self.set_view(view)
                return
        if self.follow and row is not None:
            tgt = np.array([row["obj_x"], row["obj_y"], row["obj_z"]])

        def down(code):
            return keys.get(code, 0) & p.KEY_IS_DOWN

        right = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        move = np.zeros(3)
        if down(p.B3G_LEFT_ARROW):
            move -= 0.02 * right
        if down(p.B3G_RIGHT_ARROW):
            move += 0.02 * right
        if down(p.B3G_UP_ARROW):
            move[2] += 0.02
        if down(p.B3G_DOWN_ARROW):
            move[2] -= 0.02
        zoom = down(ord("=")) or down(ord("+")) or down(ord("-"))
        if down(ord("=")) or down(ord("+")):
            dist *= 0.97
        if down(ord("-")):
            dist *= 1.03
        if move.any() or zoom or (self.follow and row is not None):
            p.resetDebugVisualizerCamera(dist, yaw, pitch, list(tgt + move))
