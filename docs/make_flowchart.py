"""Renders docs/flowchart.png: process blocks and information flow (report appendix)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

A_C, B_C, S_C, E_C = "#f6d5c3", "#cfe0f3", "#e3e3e3", "#e6f0d8"
fig, ax = plt.subplots(figsize=(14, 10.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10.5)
ax.axis("off")


def box(x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=color, ec="#333333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", wrap=True)


def arrow(x0, y0, x1, y1, text="", color="#222222", style="-|>", ls="-"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=1.4, ls=ls))
    if text:
        ax.text((x0 + x1) / 2 + 0.05, (y0 + y1) / 2 + 0.08, text, fontsize=7.5, color=color, style="italic")


# lanes
ax.add_patch(plt.Rectangle((0.15, 0.3), 4.6, 9.6, fc="#fff6f0", ec="#c98a6a", lw=1, ls="--"))
ax.add_patch(plt.Rectangle((4.95, 0.3), 3.9, 9.6, fc="#f7f7f7", ec="#999999", lw=1, ls="--"))
ax.add_patch(plt.Rectangle((9.05, 0.3), 4.8, 9.6, fc="#f0f6fd", ec="#6a8fc9", lw=1, ls="--"))
ax.text(2.45, 10.1, "ROBOT A  (UR5, leader)", ha="center", fontsize=11, weight="bold", color="#8a4b2a")
ax.text(6.9, 10.1, "SIMULATED WORLD (PyBullet, 240 Hz)", ha="center", fontsize=11, weight="bold", color="#555")
ax.text(11.45, 10.1, "ROBOT B  (Panda, follower)", ha="center", fontsize=11, weight="bold", color="#2a4f8a")

# Robot A lane
box(0.4, 8.5, 4.1, 1.1, "1. Plan\nknows the cube start and the centre point C", A_C, 9.5)
box(0.4, 6.9, 4.1, 1.2, "2. Step sequence (state machine)\npick > carry > circle > figure-eight\n> sine > return > hold", A_C, 9.5)
box(0.4, 5.3, 4.1, 1.2, "3. Target path\nsmooth moves + pattern formulas", A_C, 9.5)
box(0.4, 3.7, 4.1, 1.2, "4. Jacobian control\nwanted velocity > joint velocities", A_C, 9.5)
box(0.4, 2.1, 4.1, 1.2, "Gripper\nclose > contact > hold cube", A_C, 9.5)
box(0.4, 0.7, 4.1, 1.0, "Own joint sensors", A_C, 9.5)
for y0, y1 in ((8.5, 8.1), (6.9, 6.5), (5.3, 4.9)):
    arrow(2.45, y0, 2.45, y1)
arrow(2.45, 1.7, 2.45, 2.1)
ax.plot([4.6, 4.6], [1.2, 3.9], color="#222222", lw=1.4)
ax.plot([4.5, 4.6], [1.2, 1.2], color="#222222", lw=1.4)
arrow(4.6, 3.9, 4.5, 3.9)

# World lane
box(5.2, 7.6, 3.4, 1.4, "Physics\n240 Hz\n(both robots, tables, cube)", S_C, 9.5)
box(5.2, 5.5, 3.4, 1.4, "Camera on Robot B\n30 Hz image + depth", S_C, 9.5)
box(5.2, 3.4, 3.4, 1.4, "Delay / dropped frames\n(33 ms or 100 ms)", S_C, 9.5)
box(5.2, 1.0, 3.4, 1.6, "Monitor\nmeasures errors only\n(CSV, plots, video)", E_C, 9.5)
arrow(4.5, 4.3, 5.2, 8.0, "A joint commands")
arrow(6.9, 7.6, 6.9, 6.9, "scene")
arrow(6.9, 5.5, 6.9, 4.8, "images")
arrow(6.0, 7.6, 6.0, 2.6, "", "#3a7d44", ls="--")
ax.text(5.3, 2.8, "true poses (never fed back)", fontsize=7.5, color="#3a7d44", style="italic")

# Robot B lane
box(9.3, 8.5, 4.3, 1.1, "1. See\nfind the orange cube in the image", B_C, 9.5)
box(9.3, 6.9, 4.3, 1.2, "2. Estimate\nKalman filter: smooth +\npredict where the cube is now", B_C, 9.5)
box(9.3, 5.3, 4.3, 1.2, "3. State\nWAIT / TRACK / COAST /\nHOLD / FROZEN", B_C, 9.5)
box(9.3, 3.7, 4.3, 1.2, "4. Decide\ncamera 0.40 m in front,\nlooking at the cube", B_C, 9.5)
box(9.3, 2.1, 4.3, 1.2, "5. Move 7 joints\nJacobian control + spare joint\nkeeps a good posture", B_C, 9.5)
box(9.3, 0.7, 4.3, 1.0, "Own joint sensors", B_C, 9.5)
arrow(8.6, 4.1, 9.3, 9.0, "images")
for y0, y1 in ((8.5, 8.1), (6.9, 6.5), (5.3, 4.9), (3.7, 3.3)):
    arrow(11.45, y0, 11.45, y1)
arrow(11.45, 1.7, 11.45, 2.1)
arrow(9.3, 2.7, 8.6, 8.3, "B joint commands")
# loop / subsystem labels along the lane edges
def bracket(x, y0, y1, text, color, side):
    ax.plot([x, x], [y0, y1], color=color, lw=3, solid_capstyle="butt")
    ax.text(x + (-0.12 if side == "left" else 0.12), (y0 + y1) / 2, text, rotation=90, ha="center",
            va="center", fontsize=8.5, weight="bold", color=color)


bracket(0.27, 5.3, 9.6, "MOTION PLANNING", "#b5652f", "left")
bracket(0.27, 0.7, 4.9, "CONTROL LOOP 240 Hz", "#b5652f", "left")
bracket(13.72, 5.3, 9.6, "VISUAL TRACKING 30 Hz", "#2f5fa5", "right")
bracket(13.72, 0.7, 4.9, "CONTROL LOOP 240 Hz", "#2f5fa5", "right")
ax.text(7.0, 0.35, "Robot A and Robot B share no data: the only link is what Robot B's camera sees.",
        ha="center", fontsize=9.5, weight="bold", color="#8f2d56")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flowchart.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
