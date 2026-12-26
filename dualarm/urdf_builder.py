"""
Generates the two robot URDFs at run time (written to assets/generated/).

Robot A : UR5-style 6-DoF arm (official UR5 kinematic parameters from
          ur_description) built from primitive shapes, with a parallel
          two-finger gripper. Blue links / white joint housings, styled after
          Figure 1 of the problem statement.
Robot B : Franka Emika Panda 7-DoF (meshes from pybullet_data) with the hand
          and fingers removed and an end-effector camera added on the flange
          through a 90-degree bracket (optical axis perpendicular to the flange
          axis: keeps joint 6 mid-range while the camera looks forward).
          Link frame `camera_optical` follows the OpenCV convention
          (x right, y down, z forward).

All inertial frames are placed at the link origin, so the Jacobian returned by
calculateJacobian(localPosition=[0,0,0]) refers to the URDF link frame.
"""
import math
import os
import pybullet_data

HALF_PI = math.pi / 2
MATS = {
    "blue":  (0.13, 0.28, 0.72, 1.0),
    "white": (0.93, 0.93, 0.95, 1.0),
    "grey":  (0.40, 0.41, 0.44, 1.0),
    "dark":  (0.10, 0.10, 0.11, 1.0),
    "steel": (0.70, 0.72, 0.75, 1.0),
}
ALONG_Y = (HALF_PI, 0, 0)      # rotate a z-cylinder so its axis lies on y
ALONG_Z = (0, 0, 0)


def _f(v):
    return " ".join(f"{x:.6g}" for x in v)


def _write_atomic(path, text):
    """
    Write a per-process copy (safe when several simulations start in parallel)
    and return its path; the caller loads it and then calls publish_urdf().
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    root, ext = os.path.splitext(path)
    own = f"{root}.{os.getpid()}{ext}"
    with open(own, "w") as fh:
        fh.write(text)
    return own


def publish_urdf(own_path, path):
    """After loading: keep a copy under the canonical name for inspection (best effort)."""
    try:
        os.replace(own_path, path)
    except OSError:                  # another run holds it open (Windows): just clean up
        try:
            os.remove(own_path)
        except OSError:
            pass


def _materials():
    return "\n".join(f'  <material name="{k}"><color rgba="{_f(v)}"/></material>'
                     for k, v in MATS.items())


def _geom(kind, dims):
    if kind == "cyl":
        return f'<cylinder radius="{dims[0]}" length="{dims[1]}"/>'
    return f'<box size="{_f(dims)}"/>'


def _link(name, mass, parts=(), collide=True):
    """parts: list of (kind, dims, xyz, rpy, material)."""
    I = max(mass * 0.008, 1e-6)
    s = [f'  <link name="{name}">',
         f'    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="{mass}"/>'
         f'<inertia ixx="{I}" ixy="0" ixz="0" iyy="{I}" iyz="0" izz="{I}"/></inertial>']
    for kind, dims, xyz, rpy, mat in parts:
        o = f'<origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>'
        s.append(f'    <visual>{o}<geometry>{_geom(kind, dims)}</geometry>'
                 f'<material name="{mat}"/></visual>')
        if collide:
            s.append(f'    <collision>{o}<geometry>{_geom(kind, dims)}</geometry></collision>')
    s.append("  </link>")
    return "\n".join(s)


def _joint(name, jtype, parent, child, xyz, rpy=(0, 0, 0), axis=(0, 0, 1),
           lim=None):
    s = [f'  <joint name="{name}" type="{jtype}">',
         f'    <parent link="{parent}"/><child link="{child}"/>',
         f'    <origin xyz="{_f(xyz)}" rpy="{_f(rpy)}"/>']
    if jtype != "fixed":
        lo, hi, eff, vel = lim
        s.append(f'    <axis xyz="{_f(axis)}"/>')
        s.append(f'    <limit lower="{lo}" upper="{hi}" effort="{eff}" velocity="{vel}"/>')
        s.append('    <dynamics damping="0.5" friction="0.0"/>')
    s.append("  </joint>")
    return "\n".join(s)


# --------------------------------------------------------------------- UR5
def build_ur5_gripper_urdf(path):
    """UR5 kinematics (ur_description/ur5.urdf) + parallel gripper.

    Link indices in PyBullet:
      0 shoulder, 1 upper_arm, 2 forearm, 3 wrist_1, 4 wrist_2, 5 wrist_3,
      6 gripper_base, 7 finger_left, 8 finger_right, 9 tcp
    """
    tau = 2 * math.pi
    L = [
        _link("base_link", 4.0, [
            ("cyl", (0.085, 0.025), (0, 0, 0.0125), ALONG_Z, "grey"),
            ("cyl", (0.065, 0.07), (0, 0, 0.06), ALONG_Z, "white")]),
        _link("shoulder_link", 3.7, [
            ("cyl", (0.062, 0.13), (0, 0, 0.0), ALONG_Z, "white"),
            ("cyl", (0.056, 0.08), (0, 0.07, 0), ALONG_Y, "blue"),
            ("cyl", (0.064, 0.125), (0, 0.13585, 0), ALONG_Y, "white")]),
        _link("upper_arm_link", 8.4, [
            ("cyl", (0.050, 0.34), (0, -0.06, 0.2125), ALONG_Z, "blue"),
            ("cyl", (0.058, 0.125), (0, -0.1197, 0.425), ALONG_Y, "white")]),
        _link("forearm_link", 2.3, [
            ("cyl", (0.042, 0.33), (0, 0, 0.20), ALONG_Z, "blue")]),
        _link("wrist_1_link", 1.2, [
            ("cyl", (0.046, 0.11), (0, 0.035, 0), ALONG_Y, "white")]),
        _link("wrist_2_link", 1.2, [
            ("cyl", (0.046, 0.10), (0, 0, 0.047), ALONG_Z, "blue")]),
        _link("wrist_3_link", 0.25, [
            ("cyl", (0.046, 0.075), (0, 0.036, 0), ALONG_Y, "white"),
            ("cyl", (0.040, 0.012), (0, 0.077, 0), ALONG_Y, "steel")]),
        _link("gripper_base", 0.5, [
            ("box", (0.05, 0.12, 0.05), (0, 0, 0.025), ALONG_Z, "dark"),
            ("box", (0.035, 0.12, 0.008), (0, 0, 0.052), ALONG_Z, "grey")]),
        _link("finger_left", 0.05, [
            ("box", (0.022, 0.012, 0.045), (0, 0.006, 0.0225), ALONG_Z, "grey")]),
        _link("finger_right", 0.05, [
            ("box", (0.022, 0.012, 0.045), (0, -0.006, 0.0225), ALONG_Z, "grey")]),
        _link("tcp", 0.001, [], collide=False),
    ]
    J = [
        _joint("shoulder_pan_joint", "revolute", "base_link", "shoulder_link",
               (0, 0, 0.089159), lim=(-tau, tau, 150, 3.15)),
        _joint("shoulder_lift_joint", "revolute", "shoulder_link", "upper_arm_link",
               (0, 0.13585, 0), (0, HALF_PI, 0), (0, 1, 0), (-tau, tau, 150, 3.15)),
        _joint("elbow_joint", "revolute", "upper_arm_link", "forearm_link",
               (0, -0.1197, 0.425), axis=(0, 1, 0), lim=(-math.pi, math.pi, 150, 3.15)),
        _joint("wrist_1_joint", "revolute", "forearm_link", "wrist_1_link",
               (0, 0, 0.39225), (0, HALF_PI, 0), (0, 1, 0), (-tau, tau, 28, 3.2)),
        _joint("wrist_2_joint", "revolute", "wrist_1_link", "wrist_2_link",
               (0, 0.093, 0), axis=(0, 0, 1), lim=(-tau, tau, 28, 3.2)),
        _joint("wrist_3_joint", "revolute", "wrist_2_link", "wrist_3_link",
               (0, 0, 0.09465), axis=(0, 1, 0), lim=(-tau, tau, 28, 3.2)),
        # gripper z-axis = wrist_3 y-axis (tool approach direction)
        _joint("gripper_mount", "fixed", "wrist_3_link", "gripper_base",
               (0, 0.0823, 0), (-HALF_PI, 0, 0)),
        _joint("finger_left_joint", "prismatic", "gripper_base", "finger_left",
               (0, 0, 0.05), axis=(0, 1, 0), lim=(0.0, 0.05, 40, 0.2)),
        _joint("finger_right_joint", "prismatic", "gripper_base", "finger_right",
               (0, 0, 0.05), axis=(0, -1, 0), lim=(0.0, 0.05, 40, 0.2)),
        _joint("tcp_joint", "fixed", "gripper_base", "tcp", (0, 0, 0.075)),
    ]
    xml = ('<?xml version="1.0"?>\n<robot name="ur5_gripper">\n' + _materials()
           + "\n" + "\n".join(L) + "\n" + "\n".join(J) + "\n</robot>\n")
    return _write_atomic(path, xml)


# ------------------------------------------------------------- Panda + cam
_CAMERA_XML = """
  <joint name="camera_mount_joint" type="fixed">
    <parent link="panda_link8"/><child link="camera_link"/>
    <origin xyz="0 0 0.045" rpy="0 1.570796326795 0"/>
  </joint>
  <link name="camera_link">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.25"/>
      <inertia ixx="0.0005" ixy="0" ixz="0" iyy="0.0005" iyz="0" izz="0.0005"/></inertial>
    <visual><origin xyz="0.0 0 -0.005" rpy="0 0 0"/><geometry><box size="0.09 0.05 0.03"/></geometry><material name="cam_bracket"><color rgba="0.93 0.93 0.95 1"/></material></visual>
    <visual><origin xyz="0 0 0.012" rpy="0 0 0"/><geometry><cylinder radius="0.035" length="0.024"/></geometry><material name="cam_grey"><color rgba="0.55 0.56 0.6 1"/></material></visual>
    <visual><origin xyz="0 0 0.034" rpy="0 0 0"/><geometry><box size="0.11 0.085 0.02"/></geometry><material name="cam_black"><color rgba="0.06 0.06 0.07 1"/></material></visual>
    <visual><origin xyz="0 0 0.047" rpy="0 0 0"/><geometry><cylinder radius="0.014" length="0.008"/></geometry><material name="cam_lens"><color rgba="0.15 0.2 0.3 1"/></material></visual>
    <collision><origin xyz="0 0 0.025" rpy="0 0 0"/><geometry><box size="0.11 0.085 0.05"/></geometry></collision>
  </link>
  <joint name="camera_optical_joint" type="fixed">
    <parent link="camera_link"/><child link="camera_optical"/>
    <origin xyz="0 0 0.052" rpy="0 0 0"/>
  </joint>
  <link name="camera_optical">
    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="0.001"/>
      <inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>
  </link>
"""


def build_panda_camera_urdf(path):
    """Panda without hand + tip camera.

    Link indices: 0..6 panda_link1..7, 7 panda_link8 (flange),
                  8 camera_link, 9 camera_optical
    """
    root = os.path.join(pybullet_data.getDataPath(), "franka_panda")
    with open(os.path.join(root, "panda.urdf")) as fh:
        txt = fh.read()
    mesh_dir = os.path.join(root, "meshes").replace("\\", "/")
    txt = txt.replace("package://meshes", mesh_dir)
    cut = txt.index('<joint name="panda_hand_joint"')
    txt = txt[:cut] + _CAMERA_XML + "\n</robot>\n"
    txt = txt.replace('name="panda"', 'name="panda_camera"', 1)
    return _write_atomic(path, txt)
