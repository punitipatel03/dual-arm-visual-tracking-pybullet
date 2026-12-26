"""
Central configuration for the dual-arm decentralized visual-tracking simulation.

Coordinate frames / units (used everywhere in the package)
-----------------------------------------------------------
* World frame W : right-handed, z up, metres / radians / seconds.
    - +x points from Robot A's table towards Robot B's table.
    - The vertical motion plane is the plane x = x0 (normal = world x).
* Robot A base  : at ROBOT_A_BASE on table A, yaw 0   (its +x faces Robot B).
* Robot B base  : at ROBOT_B_BASE on table B, yaw pi  (its +x faces Robot A).
* Camera optical frame C (tip of Robot B): x right, y down, z forward (OpenCV
  convention). Pixel (u, v) = (column, row), origin top-left.

Rates
-----
* Physics + both joint-space controllers : PHYSICS_HZ (240 Hz, dt = 4.17 ms)
* Robot B camera                         : CAMERA_HZ  (30 Hz)
* Camera-to-controller latency           : CameraConfig.latency_s
"""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class SimConfig:
    physics_hz: int = 240
    camera_hz: int = 30
    gravity: float = -9.81
    max_duration_s: float = 75.0      # hard stop (safety net)
    realtime: bool = True             # GUI only: pace to wall clock
    seed: int = 7


@dataclass
class SceneConfig:
    table_height: float = 0.70
    table_size: Tuple[float, float] = (0.70, 0.90)       # (x, y)
    table_a_center: Tuple[float, float] = (-0.78, 0.0)
    table_b_center: Tuple[float, float] = (0.90, 0.0)
    robot_a_base: Tuple[float, float] = (-0.70, 0.0)    # on table A top
    robot_b_base: Tuple[float, float] = (0.76, 0.0)     # on table B top
    object_size: float = 0.05                           # cube edge [m]
    object_start_xy: Tuple[float, float] = (-0.52, -0.30)  # on table A
    object_rgba: Tuple[float, float, float, float] = (1.0, 0.33, 0.0, 1.0)
    # Visual-only occluder bar (robustness test), hangs in the line of sight
    occluder: bool = False
    occluder_xy: Tuple[float, float] = (0.05, 0.075)
    occluder_width: float = 0.035


@dataclass
class MotionConfig:
    """Robot A motion pattern, all expressed in the WORLD frame."""
    hold_point: Tuple[float, float, float] = (-0.15, 0.0, 1.10)   # (x0, y0, z0)
    circle_radius: float = 0.12
    circle_period_s: float = 9.0
    lissajous_a: float = 0.14        # y amplitude  : y = a sin(th)
    lissajous_b: float = 0.085       # z amplitude  : z = b sin(2 th)
    lissajous_period_s: float = 11.0
    # In/out sine along the plane normal (x):
    #   "sequential": flat circle -> flat figure-eight -> separate SINE phase
    #   "blended"   : the sine is superimposed on both curves (perp_cycles per lap)
    perp_mode: str = "sequential"
    perp_amplitude: float = 0.04     # [m]
    sine_cycles: int = 3             # waves in the separate SINE phase
    sine_period_s: float = 8.0       # duration of the SINE phase
    sine_travel: float = 0.12        # SINE sweeps z from z0+L to z0-L while x waves in/out
    perp_cycles: int = 2             # waves per lap in "blended" mode
    pattern_ramp_s: float = 1.2      # smooth speed ramp-in/out inside each pattern
    lead_s: float = 1.6              # ramp from centre to circle start / back
    hold_before_s: float = 2.5       # hold at centre before patterns
    final_hold_s: float = 4.5        # hold at centre at the end
    abrupt: bool = False             # True -> constant speed without ramps (velocity
                                     # discontinuities at pattern boundaries)


@dataclass
class CameraConfig:
    width: int = 320
    height: int = 240
    fov_v_deg: float = 58.0
    near: float = 0.02
    far: float = 3.0
    latency_s: float = 0.033          # capture -> controller delay
    dropout_prob: float = 0.0         # random frame loss probability
    blackouts: List[Tuple[float, float]] = field(default_factory=list)
    depth_noise_m: float = 0.0015
    max_range_m: float = 0.80         # tracking range gate (acquisition)


@dataclass
class FollowerConfig:
    """Robot B (decentralized follower) controller parameters."""
    standoff_m: float = 0.40          # desired camera-object distance
    min_standoff_m: float = 0.25      # safety: never closer than this
    # Home pose of the camera, expressed in ROBOT B's BASE frame
    home_cam_pos_base: Tuple[float, float, float] = (0.48, 0.0, 0.40)
    acquire_frames: int = 3           # consecutive detections to acquire
    coast_timeout_s: float = 0.35     # predict-only after this w/o detection
    lost_timeout_s: float = 1.5       # then hold pose and wait to reacquire
    gate_m: float = 0.15              # measurement outlier gate
    kp_pos: float = 10.0              # [1/s]  (chosen by parallel gain sweep)
    kp_ori: float = 10.0              # [1/s]
    ff_gain: float = 1.0              # object velocity feed-forward
    v_max: float = 0.8                # Cartesian speed clamp [m/s]
    w_max: float = 2.5                # angular speed clamp [rad/s]
    damping: float = 0.05             # DLS max damping
    manip_threshold: float = 0.03     # manipulability where damping starts
    null_gain: float = 1.5            # posture attraction in null space
    limit_gain: float = 2.0           # joint-limit repulsion in null space
    qd_scale: float = 0.85            # fraction of URDF velocity limits
    soft_margin_rad: float = 0.05     # soft joint-limit margin
    kf_q_accel: float = 3.0           # KF process noise (accel PSD)
    freeze_still_s: float = 3.0       # still this long (after motion) -> freeze
    freeze_speed: float = 0.012       # [m/s] "still" threshold
    motion_seen_speed: float = 0.05   # object must have moved this fast first


@dataclass
class LeaderConfig:
    kp_pos: float = 8.0
    kp_ori: float = 8.0
    damping: float = 0.04
    qd_scale: float = 0.9
    gripper_open: float = 0.045       # finger inner-face offset [m]
    gripper_closed: float = 0.0235
    # Home TCP pose in world frame (gripper pointing down)
    home_tcp: Tuple[float, float, float] = (-0.42, 0.0, 1.05)


@dataclass
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    follower: FollowerConfig = field(default_factory=FollowerConfig)
    leader: LeaderConfig = field(default_factory=LeaderConfig)


def make_config(preset: str = "nominal") -> Config:
    cfg = Config()
    if preset == "stress":
        # Robustness test: 3x latency, random frame loss, a 0.6 s camera
        # blackout at the end of the circle, a physical occluder bar, and abrupt pattern
        # switching (velocity discontinuities).
        cfg.camera.latency_s = 0.100
        cfg.camera.dropout_prob = 0.15
        cfg.camera.blackouts = [(25.0, 25.6)]
        cfg.scene.occluder = True
        cfg.motion.abrupt = True
    elif preset != "nominal":
        raise ValueError(f"unknown preset {preset!r}")
    return cfg
