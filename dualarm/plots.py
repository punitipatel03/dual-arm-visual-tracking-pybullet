"""Tracking-performance plots generated from metrics_log.csv."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PHASE_COLORS = {"TRANSFER": "#dddddd", "HOLD": "#eeeeee", "CIRCLE_LEADIN": "#d6e6f5",
                "CIRCLE": "#bcd5ee", "CIRCLE_LEADOUT": "#d6e6f5", "LISSAJOUS": "#f6dcc0", "SINE_LEADIN": "#e8f4e2", "SINE": "#d9ecd0", "SINE_LEADOUT": "#e8f4e2",
                "RETURN": "#e8e8d0", "FINAL_HOLD": "#eeeeee"}


def _load(path):
    rows = list(csv.DictReader(open(path)))
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
        except ValueError:
            cols[k] = np.array([r[k] for r in rows])
    return cols


def _shade(ax, d):
    ph, t = d["phase_A"], d["t"]
    start = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[start]:
            c = PHASE_COLORS.get(ph[start])
            if c:
                ax.axvspan(t[start], t[i - 1], color=c, lw=0, zorder=0)
            start = i


def make_plots(csv_path, out_dir, cfg):
    d = _load(csv_path)
    t = d["t"]
    files = []
    trk = np.isin(d["state_B"], ["TRACK", "COAST", "FROZEN", "HOLD"])
    mot = np.isin(d["phase_A"], ["CIRCLE_LEADIN", "CIRCLE", "CIRCLE_LEADOUT", "LISSAJOUS", "SINE_LEADIN", "SINE", "SINE_LEADOUT", "RETURN"])
    t0 = t[np.argmax(trk)] - 1.0 if trk.any() else 0

    # 1) path in the vertical plane: object vs camera (camera shifted by standoff)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, ph, title in ((axs[0], ["CIRCLE_LEADIN", "CIRCLE", "CIRCLE_LEADOUT"], "Circle"),
                          (axs[1], ["LISSAJOUS"], "Lissajous (figure-eight)")):
        m = np.isin(d["phase_A"], ph)
        ax.plot(d["obj_y"][m], d["obj_z"][m], "-", color="#d1495b", lw=2.5, label="object (Robot A)")
        ax.plot(d["cam_y"][m], d["cam_z"][m], "--", color="#2e5eaa", lw=1.6, label="tip camera (Robot B)")
        ax.set_aspect("equal")
        ax.set_xlabel("world y [m]")
        ax.set_ylabel("world z [m]")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Motion pattern in the vertical plane: object vs Robot B camera")
    fig.tight_layout()
    f = os.path.join(out_dir, "plot_paths.png")
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)

    # 2) per-axis tracking (object vs camera)
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, k, lab in zip(axs, "xyz", ["x (plane normal, in/out)", "y (horizontal)", "z (vertical)"]):
        _shade(ax, d)
        off = cfg.follower.standoff_m if k == "x" else 0.0
        ax.plot(t, d[f"obj_{k}"], color="#d1495b", lw=2, label="object")
        ax.plot(t, d[f"cam_{k}"] - off, "--", color="#2e5eaa", lw=1.4,
                label="camera" + (" - standoff" if off else ""))
        ax.set_ylabel(f"{lab} [m]", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(t0, t[-1])
    axs[0].legend(loc="upper left", fontsize=8)
    axs[-1].set_xlabel("time [s]")
    fig.suptitle("Per-axis synchronization (shaded: Robot A phase)")
    fig.tight_layout()
    f = os.path.join(out_dir, "plot_axes.png")
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)

    # 3) errors
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    e = np.where(trk, d["center_err_px"], np.nan)
    _shade(axs[0], d)
    axs[0].plot(t, e, color="#2e5eaa", lw=1)
    axs[0].set_ylabel("centering error [px]")
    _shade(axs[1], d)
    axs[1].plot(t, np.where(trk, 1000 * d["depth_err_m"], np.nan), color="#3a7d44", lw=1)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_ylabel("depth error [mm]")
    _shade(axs[2], d)
    axs[2].plot(t, np.where(trk, 1000 * d["rel_pose_err_m"], np.nan), color="#8f2d56", lw=1)
    axs[2].set_ylabel("rel. position error [mm]")
    det = d["detected"] < 0.5
    # y-range from the settled tracking period (acquisition transient clipped)
    settled = trk & (t > t0 + 3.0)
    keys = [d["center_err_px"], 1000 * d["depth_err_m"], 1000 * d["rel_pose_err_m"]]
    for ax, k in zip(axs, keys):
        if settled.any():
            lo_, hi_ = np.nanmin(k[settled]), np.nanmax(k[settled])
            pad = 0.15 * (hi_ - lo_ + 1e-6)
            ax.set_ylim(min(lo_ - pad, 0), hi_ + pad)
    axs[0].text(t0 + 0.1, axs[0].get_ylim()[1] * 0.85, "acquisition\ntransient\n(clipped)", fontsize=7, color="#555")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.set_xlim(t0, t[-1])
        lost = trk & det
        if lost.any():
            ax.plot(t[lost], np.full(lost.sum(), ax.get_ylim()[1] * 0.95), "|", color="r", ms=4)
    axs[-1].set_xlabel("time [s]")
    me = np.nanmean(d["center_err_px"][mot]) if mot.any() else np.nan
    fig.suptitle(f"Tracking errors (motion-phase mean centering error {me:.2f} px; red ticks = no detection)")
    fig.tight_layout()
    f = os.path.join(out_dir, "plot_errors.png")
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)

    # 4) Robot B joints (normalised to limits) + clearances
    # Panda joint limits (franka_panda/panda.urdf)
    lo = np.array([-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671])
    hi = np.array([2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671])
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    _shade(axs[0], d)
    for i in range(7):
        axs[0].plot(t, (d[f"qB{i + 1}"] - lo[i]) / (hi[i] - lo[i]), lw=1.2, label=f"q{i + 1}")
    axs[0].axhspan(0, 0.02, color="r", alpha=0.3)
    axs[0].axhspan(0.98, 1, color="r", alpha=0.3)
    axs[0].set_ylim(0, 1)
    axs[0].set_ylabel("Robot B joint (0=lower, 1=upper)")
    axs[0].legend(ncol=7, fontsize=7, loc="upper center")
    _shade(axs[1], d)
    axs[1].plot(t, d["clear_arm_arm_m"], label="arm-arm (incl. object)", color="#d1495b")
    axs[1].plot(t, d["clear_arm_table_m"], label="arm-table", color="#3a7d44")
    axs[1].set_ylabel("clearance [m]")
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[1].set_xlim(0, t[-1])
    axs[-1].set_xlabel("time [s]")
    fig.suptitle("Joint-limit margin (redundancy resolution) and safety clearances")
    fig.tight_layout()
    f = os.path.join(out_dir, "plot_joints_clearance.png")
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)
    files.append(plot_pattern_check(csv_path, out_dir, cfg))
    return files


def plot_pattern_check(csv_path, out_dir, cfg):
    """
    Robot A motion check: the measured cube path against the exact formulas
    (patterns.py):
      circle       y = r cos th,  z = r sin th     (flat in the plane)
      figure-eight y = a sin th,  z = b sin 2th    (flat in the plane)
      sine         x = A sin(n th), z = L - 2L th/2pi  (sine wave across the plane)
    In "blended" mode the bottom row shows the sine superimposed on each curve.
    """
    from . import patterns
    d = _load(csv_path)
    mc = cfg.motion
    x0, y0, z0 = mc.hold_point
    t, ph = d["t"], d["phase_A"]
    th = np.linspace(0, 2 * np.pi, 400)
    ideal_kw = dict(color="#9ab8e8", lw=7)
    meas_kw = dict(color="#d1495b", lw=1.6)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))

    # --- top: curves in the plane
    for ax, name, (iy, iz), title in (
            (axs[0, 0], "CIRCLE", (mc.circle_radius * np.cos(th), mc.circle_radius * np.sin(th)),
             f"Circle in the plane (r = {100 * mc.circle_radius:.0f} cm)"),
            (axs[0, 1], "LISSAJOUS", (mc.lissajous_a * np.sin(th), mc.lissajous_b * np.sin(2 * th)),
             "Figure-eight in the plane (y = a sin\u03b8, z = b sin2\u03b8)")):
        m = ph == name
        ax.plot(100 * iy, 100 * iz, label="ideal formula", **ideal_kw)
        ax.plot(100 * (d["obj_y"][m] - y0), 100 * (d["obj_z"][m] - z0), label="measured cube", **meas_kw)
        ax.set_aspect("equal")
        ax.set_xlabel("y - y0 [cm]")
        ax.set_ylabel("z - z0 [cm]")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    if mc.perp_mode == "sequential":
        # --- bottom-left: flatness of both curves (distance from the plane)
        ax = axs[1, 0]
        for name, c in (("CIRCLE", "#2e5eaa"), ("LISSAJOUS", "#e08a00")):
            m = ph == name
            ax.plot(t[m] - t[m][0], 1000 * (d["obj_x"][m] - x0), color=c, lw=1.4,
                    label=f"{name.lower()}: max |x - x0| = {1000 * np.max(np.abs(d['obj_x'][m] - x0)):.2f} mm")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-2, 2)
        ax.set_xlabel("time in pattern [s]")
        ax.set_ylabel("distance from plane [mm]")
        ax.set_title("Curves stay flat on the plane", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        # --- bottom-right: the sine wave, seen from the side (plane edge-on)
        ax = axs[1, 1]
        m = ph == "SINE"
        L = mc.sine_travel
        zz = np.linspace(L, -L, 400)
        ideal_x = mc.perp_amplitude * np.sin(mc.sine_cycles * np.pi * (L - zz) / L)
        ax.plot(100 * ideal_x, 100 * zz, label="ideal sine", **ideal_kw)
        ax.plot(100 * (d["obj_x"][m] - x0), 100 * (d["obj_z"][m] - z0), label="measured cube", **meas_kw)
        ax.axvline(0, color="#2e8b57", lw=1.2, label="reference plane (edge-on)")
        ax.set_aspect("equal")
        ax.set_xlim(-8, 8)
        ax.set_xlabel("x - x0 [cm]  (perpendicular to plane)")
        ax.set_ylabel("z - z0 [cm]")
        ax.set_title(f"Sine wave perpendicular to the plane (A = {100 * mc.perp_amplitude:.0f} cm, "
                     f"{mc.sine_cycles} waves)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    else:
        for ax, (name, kind) in zip(axs[1], (("CIRCLE", "circle"), ("LISSAJOUS", "lissajous"))):
            m = ph == name
            tt = t[m] - t[m][0]
            T = patterns.period(mc, kind)
            ideal = np.array([patterns.position(mc, kind, x, T)[0] - x0 for x in tt])
            ax.plot(tt, 100 * ideal, label="ideal  A sin(k\u03b8)", **ideal_kw)
            ax.plot(tt, 100 * (d["obj_x"][m] - x0), label="measured cube", **meas_kw)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel(f"time in {name.lower()} [s]")
            ax.set_ylabel("x - x0 [cm]")
            ax.set_title(f"Sine superimposed on the {name.lower()}", fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Robot A motion check: measured cube path vs exact pattern formulas", fontsize=12)
    fig.tight_layout()
    f = os.path.join(out_dir, "plot_pattern_check.png")
    fig.savefig(f, dpi=140)
    plt.close(fig)
    return f
