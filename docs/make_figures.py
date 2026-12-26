"""
The tracking figure for the technical report, drawn from the simulation logs
(outputs/<preset>/metrics_log.csv). Used by make_report.py.

    fig_tracking.png - Robot B: centering and distance error, nominal vs stress
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "outputs")

PHASES = [("CIRCLE", "circle", "#dbe8f7"), ("LISSAJOUS", "figure-eight", "#fbe5cc"),
          ("SINE", "sine", "#dcefd6")]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(preset):
    with open(os.path.join(OUT, preset, "metrics_log.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))

    def col(k):
        return np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
    d = {k: col(k) for k in ("t", "obj_x", "obj_y", "obj_z", "center_err_px", "depth_err_m")}
    d["phase"] = np.array([r["phase_A"] for r in rows])
    return d


def shade(ax, d):
    for key, label, color in PHASES:
        m = np.char.startswith(d["phase"].astype(str), key)
        if m.any():
            t0, t1 = d["t"][m][0], d["t"][m][-1]
            ax.axvspan(t0, t1, color=color, lw=0, zorder=0)


def fig_tracking(dn, ds, path):
    fig, axs = plt.subplots(2, 2, figsize=(10, 4.6), sharex=True)
    for j, (d, name, lat) in enumerate(((dn, "Nominal", "33 ms delay"),
                                         (ds, "Stress", "100 ms delay, frame loss, blackout, occluder"))):
        keep = d["t"] >= 11.0                           # after B has locked on (acquired at ~8.6 s)
        for i, (key, scale, ylab, color) in enumerate((("center_err_px", 1, "centering error [px]", "#2e5eaa"),
                                                        ("depth_err_m", 1000, "distance error [mm]", "#2e8b57"))):
            ax = axs[i, j]
            shade(ax, d)
            ax.plot(d["t"][keep], scale * d[key][keep], color=color, lw=0.7)
            if name == "Stress":
                ax.axvspan(25.0, 25.6, color="#777777", alpha=0.35, lw=0, zorder=0)
            ax.set_xlim(11, 52)
            if i == 1:
                ax.axhline(0, color="k", lw=0.5)
                ax.set_xlabel("time [s]")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.25)
        axs[0, j].set_title(f"{name} ({lat})", fontsize=9)
    axs[0, 1].annotate("blackout", (25.3, axs[0, 1].get_ylim()[1] * 0.75), xytext=(18.5, axs[0, 1].get_ylim()[1] * 0.85),
                       fontsize=7.5, color="#444", arrowprops=dict(arrowstyle="->", color="#444", lw=0.8))
    for key, label, color in PHASES:
        m = np.char.startswith(dn["phase"].astype(str), key)
        if m.any():
            axs[0, 0].text(dn["t"][m].mean(), axs[0, 0].get_ylim()[1] * 0.92, label, ha="center", fontsize=7.5,
                           color="#555")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make():
    dn, ds = load("nominal"), load("stress")
    pt = os.path.join(HERE, "fig_tracking.png")
    fig_tracking(dn, ds, pt)
    return pt


if __name__ == "__main__":
    print(make())
