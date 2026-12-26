"""
Single definition of the motion patterns (used by Robot A, the GUI drawing,
the evaluation and the plots, so all of them agree exactly).

Phase law theta(t), t in [0, T], total 2*pi:
  * constant angular speed w for most of the cycle -> the circle is traced at
    constant speed and the perpendicular sine has a regular period in time;
  * smooth ramp-in / ramp-out of length Tr (raised-cosine speed profile), so
    the pattern starts and ends at the hold point C with zero velocity.

      w(t) = w_max * (1 - cos(pi t / Tr)) / 2      0 <= t < Tr
           = w_max                                 Tr <= t <= T - Tr
           = mirror of the ramp-in                 T - Tr < t <= T
      w_max = 2*pi / (T - Tr)

  abrupt=True: theta = 2*pi*t/T (constant speed, velocity steps at the ends).

Offsets from C (world frame, plane x = x0):
  circle       : y = r cos(th),  z = r sin(th)              (flat in the plane)
  figure-eight : y = a sin(th),  z = b sin(2 th)            (flat in the plane)
  sine         : a real sine wave in space, perpendicular to the plane:
                 z = +L - 2L th/(2 pi)    (sweeps top -> bottom through C)
                 x =  A sin(n th)         (in/out along the plane normal)
                 Both use the same th, so x(z) = -A sin(n pi (z - L)/L) is an
                 exact sine curve whatever the timing. It lies in the vertical
                 plane y = y0, which is perpendicular to the reference plane.
  perp_mode="blended" instead adds x = A sin(k th) to both curves.
"""
import math

import numpy as np


def phase(t, T, ramp, abrupt=False):
    t = min(max(t, 0.0), T)
    if abrupt:
        return 2 * math.pi * t / T
    ramp = min(ramp, T / 2)
    w = 2 * math.pi / (T - ramp)

    def ramp_int(x):            # integral of the raised-cosine ramp from 0 to x
        return w * (x / 2 - ramp / (2 * math.pi) * math.sin(math.pi * x / ramp))

    if t < ramp:
        return ramp_int(t)
    if t <= T - ramp:
        return ramp_int(ramp) + w * (t - ramp)
    return 2 * math.pi - ramp_int(T - t)


def period(mc, kind):
    return {"circle": mc.circle_period_s, "lissajous": mc.lissajous_period_s,
            "sine": mc.sine_period_s}[kind]


def offset(mc, kind, th):
    if kind == "sine":                       # sine wave across the plane (x in/out, z sweep)
        L = mc.sine_travel
        return np.array([mc.perp_amplitude * math.sin(mc.sine_cycles * th), 0.0,
                         L - 2 * L * th / (2 * math.pi)])
    if kind == "circle":
        dy, dz = mc.circle_radius * math.cos(th), mc.circle_radius * math.sin(th)
    else:
        dy, dz = mc.lissajous_a * math.sin(th), mc.lissajous_b * math.sin(2 * th)
    dx = mc.perp_amplitude * math.sin(mc.perp_cycles * th) if mc.perp_mode == "blended" else 0.0
    return np.array([dx, dy, dz])


def position(mc, kind, t, T):
    """World position of the object centre at time t into the pattern."""
    th = phase(t, T, mc.pattern_ramp_s, mc.abrupt)
    return np.array(mc.hold_point) + offset(mc, kind, th)
