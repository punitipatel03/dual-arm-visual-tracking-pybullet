"""
World construction: floor, two facing work tables (Figure 1 style: white top,
aluminium frame, lower shelf), both robots, the marker cube and the optional
occluder bar used in robustness tests.
"""
import math
import os
import numpy as np
import pybullet as p
import pybullet_data

from .urdf_builder import build_ur5_gripper_urdf, build_panda_camera_urdf, publish_urdf

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "generated")

BLUE = (0.13, 0.28, 0.72, 1.0)
WHITE = (0.93, 0.93, 0.95, 1.0)


def _table(center, size, height):
    """Static table: top slab + aluminium frame + legs + lower shelf."""
    sx, sy = size
    top_t = 0.04
    leg = 0.045
    vis, col = [], []

    def box(half, pos, rgba, collide=True):
        vis.append((half, pos, rgba))
        if collide:
            col.append((half, pos))

    white, alu, shelf = (0.95, 0.95, 0.96, 1), (0.72, 0.74, 0.77, 1), (0.85, 0.86, 0.88, 1)
    box((sx / 2, sy / 2, top_t / 2), (0, 0, height - top_t / 2), white)
    # frame rails under the top
    box((sx / 2, 0.02, 0.03), (0, sy / 2 - 0.02, height - top_t - 0.03), alu, False)
    box((sx / 2, 0.02, 0.03), (0, -sy / 2 + 0.02, height - top_t - 0.03), alu, False)
    box((0.02, sy / 2, 0.03), (sx / 2 - 0.02, 0, height - top_t - 0.03), alu, False)
    box((0.02, sy / 2, 0.03), (-sx / 2 + 0.02, 0, height - top_t - 0.03), alu, False)
    for ix in (-1, 1):
        for iy in (-1, 1):
            box((leg / 2, leg / 2, (height - top_t) / 2),
                (ix * (sx / 2 - leg / 2), iy * (sy / 2 - leg / 2), (height - top_t) / 2), alu)
    box((sx / 2 - 0.03, sy / 2 - 0.03, 0.012), (0, 0, 0.14), shelf, False)

    vs = p.createVisualShapeArray(
        shapeTypes=[p.GEOM_BOX] * len(vis),
        halfExtents=[v[0] for v in vis],
        visualFramePositions=[v[1] for v in vis],
        rgbaColors=[v[2] for v in vis])
    cs = p.createCollisionShapeArray(
        shapeTypes=[p.GEOM_BOX] * len(col),
        halfExtents=[c[0] for c in col],
        collisionFramePositions=[c[1] for c in col])
    return p.createMultiBody(0, cs, vs, basePosition=(center[0], center[1], 0))


def _marker_cube(size, rgba, pos):
    """Orange cube with dark square markers on the four side faces and the top."""
    h = size / 2
    th = 0.0008
    m = 0.6 * h
    shapes = [((h, h, h), (0, 0, 0), rgba)]
    for ax in range(2):
        for sgn in (-1, 1):
            half = [m, m, m]
            half[ax] = th
            off = [0, 0, 0]
            off[ax] = sgn * (h + th)
            shapes.append((tuple(half), tuple(off), (0.08, 0.08, 0.1, 1)))
            half2 = [m * 0.4] * 3
            half2[ax] = th
            off2 = list(off)
            off2[ax] = sgn * (h + 2.5 * th)
            shapes.append((tuple(half2), tuple(off2), (0.95, 0.95, 0.95, 1)))
    shapes.append(((m, m, th), (0, 0, h + th), (0.08, 0.08, 0.1, 1)))
    vs = p.createVisualShapeArray(
        shapeTypes=[p.GEOM_BOX] * len(shapes),
        halfExtents=[s[0] for s in shapes],
        visualFramePositions=[s[1] for s in shapes],
        rgbaColors=[s[2] for s in shapes])
    cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=(h, h, h))
    body = p.createMultiBody(0.08, cs, vs, basePosition=pos)
    p.changeDynamics(body, -1, lateralFriction=1.2, spinningFriction=0.01)
    return body


class Scene:
    def __init__(self, cfg):
        sc = cfg.scene
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, cfg.sim.gravity)
        self.plane = p.loadURDF("plane.urdf")
        p.changeVisualShape(self.plane, -1, rgbaColor=(0.36, 0.37, 0.39, 1))
        h = sc.table_height
        self.table_a = _table(sc.table_a_center, sc.table_size, h)
        self.table_b = _table(sc.table_b_center, sc.table_size, h)
        self.tables = [self.table_a, self.table_b]

        ur_final = os.path.join(ASSET_DIR, "ur5_gripper.urdf")
        pd_final = os.path.join(ASSET_DIR, "panda_camera.urdf")
        ur_path = build_ur5_gripper_urdf(ur_final)
        pd_path = build_panda_camera_urdf(pd_final)
        self.robot_a = p.loadURDF(ur_path, (sc.robot_a_base[0], sc.robot_a_base[1], h),
                                  p.getQuaternionFromEuler((0, 0, 0)), useFixedBase=True)
        self.robot_b = p.loadURDF(pd_path, (sc.robot_b_base[0], sc.robot_b_base[1], h),
                                  p.getQuaternionFromEuler((0, 0, math.pi)), useFixedBase=True)
        publish_urdf(ur_path, ur_final)
        publish_urdf(pd_path, pd_final)
        self._style_panda()

        sx, sy = sc.object_start_xy
        self.object_start = np.array([sx, sy, h + sc.object_size / 2 + 0.001])
        self.object = _marker_cube(sc.object_size, sc.object_rgba, self.object_start)

        self.occluder = None
        if sc.occluder:
            # visual-only bar hanging from above: blocks the view, not the arms
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=(0.01, sc.occluder_width / 2, 0.35),
                                     rgbaColor=(0.25, 0.25, 0.27, 1))
            ox, oy = sc.occluder_xy
            self.occluder = p.createMultiBody(0, -1, vs, basePosition=(ox, oy, 1.38))

    def _style_panda(self):
        """Blue / white alternating links like the arms in Figure 1."""
        for link in range(-1, 8):
            rgba = BLUE if link in (0, 2, 4, 6) else WHITE
            try:
                p.changeVisualShape(self.robot_b, link, rgbaColor=rgba, textureUniqueId=-1)
            except p.error:
                p.changeVisualShape(self.robot_b, link, rgbaColor=rgba)
