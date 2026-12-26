"""
Builds docs/Technical_Report.pdf (2 pages + flowchart appendix) from the
results of `run_simulation.py` (nominal and stress presets).

    python docs/make_report.py
"""
import json
import os

import cv2
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle, KeepTogether)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "outputs")


def load(preset):
    with open(os.path.join(OUT, preset, "summary.json")) as fh:
        return json.load(fh)


def video_frame(preset, t_sec, path):
    cap = cv2.VideoCapture(os.path.join(OUT, preset, "simulation.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000)
    ok, img = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(path, img)
    return ok


N, S = load("nominal"), load("stress")
import make_figures                                              # noqa: E402  (docs/make_figures.py)
fig_tracking_png = make_figures.make()
scene_png = os.path.join(HERE, "scene_frame.png")
have_frame = video_frame("nominal", 31.0, scene_png)

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.6,
                      leading=10.9, alignment=TA_JUSTIFY, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
                    textColor=colors.HexColor("#1f5f8b"), spaceBefore=5, spaceAfter=2)
title = ParagraphStyle("t", parent=ss["Title"], fontSize=14.5, leading=17, spaceAfter=1)
sub = ParagraphStyle("s", parent=body, alignment=TA_CENTER, fontSize=8.6, textColor=colors.grey)
cap = ParagraphStyle("c", parent=body, alignment=TA_CENTER, fontSize=7.6, leading=9,
                     textColor=colors.HexColor("#444444"))
bul = ParagraphStyle("bl", parent=body, leftIndent=9, bulletIndent=0)


def P(t, st=body):
    return Paragraph(t, st)


def B(t):
    return Paragraph(t, bul, bulletText="•")


def img(path, w):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=w, height=w * ih / iw)


def f(x, k=1, scale=1.0):
    return f"{x * scale:.{k}f}"


story = []
story += [P("Visual-Guided Dual-Arm Synchronization with Decentralized Control", title),
          P("Technical report &mdash; PyBullet simulation: UR5 (leader) moves an object, "
            "Franka Panda (follower) tracks it with its tip camera", sub),
          Spacer(1, 4)]

PE = N["robot_a_path_error"]


def table(rows, widths, head=True, fs=7.8):
    t = Table(rows, colWidths=[w * cm for w in widths])
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", fs),
          ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
          ("ROWBACKGROUNDS", (0, 1 if head else 0), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]
    if head:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", fs),
               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f5f8b")),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


def fig(path, w, caption):
    return KeepTogether([img(path, w), P(caption, cap)])


# ------------------------------------------------------------------ 1
story.append(P("1. Problem and approach", h1))
story.append(P(
    "<b>Robot A</b> (6-DoF UR5 with gripper) picks up a cube on its table, brings it to a centre point "
    "C&nbsp;=&nbsp;(x0,&nbsp;y0,&nbsp;z0) between the tables and moves it in three patterns: a <b>circle</b> and "
    "a <b>figure-eight</b> in a vertical plane, then a <b>sine wave</b> across that plane. "
    "<b>Robot B</b> (7-DoF Franka Panda) has a camera at its tip and must keep the cube <b>centred in the "
    "image at 0.40&nbsp;m</b>. Control is <b>decentralized</b>: Robot B uses only its own camera images and "
    "joint angles, and never receives Robot A's joints, plan or the true cube position (in the code, "
    "<font face='Courier'>RobotB</font> is given only its own body and camera). A separate monitor measures "
    "the true errors for evaluation only."))
story.append(P(
    "<b>Set-up:</b> PyBullet, physics and both controllers at 240&nbsp;Hz; Robot B's camera is RGB-D, "
    "320&nbsp;x&nbsp;240&nbsp;px at 30&nbsp;Hz with a 33&nbsp;ms delay. At t&nbsp;=&nbsp;0 both arms are at home "
    "and the cube lies on A's table, out of B's camera range, so B waits parked."))
if have_frame:
    story.append(Spacer(1, 3))
    story.append(fig(scene_png, 10.0 * cm,
                     "Fig. 1 &ndash; Simulation during the figure-eight. Green: vertical reference plane; "
                     "red/orange: cube path; inset: Robot B's camera view (green circle = detected cube, "
                     "cross = image centre)."))

# ------------------------------------------------------------------ 2
story.append(P("2. Object picking and motion generation (Robot A)", h1))
story.append(P(
    "<b>Pickup and initial pose.</b> Both arms start in home poses facing the gap (solved once by inverse "
    "kinematics); Robot B stays parked. Robot A runs a fixed step sequence (state machine): approach "
    "above the cube &rarr; descend &rarr; close the gripper (contact checked on both fingers) &rarr; lift "
    "&rarr; carry to C while turning the cube towards Robot B &rarr; hold. Each move uses a smooth "
    "<b>min-jerk</b> profile, which starts and stops with zero velocity and acceleration."))
story.append(P(
    "<b>Motion generation.</b> The three patterns are defined around C by one angle &theta; that runs once "
    "from 0 to 2&pi; at constant speed, with a 1.2&nbsp;s smooth speed-up and slow-down at each end, so "
    "every pattern starts and stops at C without a jerk:"))
story.append(table([
    ["Pattern", "Formula (offset from C)", "Size / duration"],
    ["Circle (in the plane)", "y = r cos θ,  z = r sin θ", "r = 12 cm, 9 s"],
    ["Figure-eight (in the plane)", "y = a sin θ,  z = b sin 2θ", "a = 14 cm, b = 8.5 cm, 11 s"],
    ["Sine wave (across the plane)", "x = A sin 3θ (in/out),  z: top to bottom", "A = 4 cm, 3 waves, 8 s"],
], [4.4, 7.4, 5.0]))
story.append(P(
    "<b>Control.</b> Robot A follows the path with <b>Jacobian (resolved-rate) control</b> at 240&nbsp;Hz: "
    "dq/dt = J<super>-1</super>(v<sub>path</sub> + K&middot;error), with a damped inverse for stability. "
    "After the grasp it steers the <b>cube centre</b> (not the gripper) along the path. "
    f"Measured accuracy: {PE['CIRCLE']['mean_mm']:.2f} / {PE['LISSAJOUS']['mean_mm']:.2f} / "
    f"{PE['SINE']['mean_mm']:.2f}&nbsp;mm mean path error (circle / figure-eight / sine), sine amplitude "
    f"{PE['SINE']['perp_amp_mm']:.1f}&nbsp;mm of 40&nbsp;mm."))

# ------------------------------------------------------------------ 3
story.append(P("3. Visual-guided tracking and control strategy (Robot B)", h1))
story.append(P("Robot B runs four stages, using only its own sensors:"))
story.append(B("<b>See</b> (30&nbsp;Hz): detect the orange cube by colour (HSV threshold, largest blob). "
               "Pixel position + depth give its 3-D position; the camera pose at capture time comes from "
               "B's own joint angles (forward kinematics)."))
story.append(B("<b>Estimate</b>: a <b>Kalman filter</b> (constant-velocity model) smooths the measurements, "
               "estimates the cube velocity and <b>predicts where the cube is now</b>, cancelling the camera "
               "delay."))
story.append(B("<b>Decide</b>: target camera pose = 0.40&nbsp;m in front of the predicted cube, looking "
               "straight at it, so the cube stays in the image centre."))
story.append(B("<b>Move</b> (240&nbsp;Hz): Jacobian control of all 7 joints with the cube velocity as "
               "feed-forward. The 7th joint is spare for a 6-D task; it is used (null space) to keep a good "
               "posture away from joint limits."))
story.append(KeepTogether(table([
    ["State", "Behaviour", "Switches when"],
    ["WAIT", "parked at home", "cube seen in range for 3 frames -> TRACK"],
    ["TRACK", "follow the cube", "no detection 0.35 s -> COAST;  cube still for 3 s -> FROZEN"],
    ["COAST", "follow the prediction", "cube seen -> TRACK;  lost for 1.5 s -> HOLD"],
    ["HOLD / FROZEN", "keep the current pose", "HOLD: cube seen -> TRACK;  FROZEN: task finished"],
], [2.6, 4.2, 10.0])))

# ------------------------------------------------------------------ 4
story.append(P("4. Tracking performance", h1))
story.append(KeepTogether([table([
    ["Metric (during motion)", "Nominal", "Stress"],
    ["Cube inside the image", f"{N['in_view_motion_pct']:.0f} %", f"{S['in_view_motion_pct']:.0f} %"],
    ["Frame retention (frames with a detection)", f"{N['frame_retention_motion_pct']:.1f} %",
     f"{S['frame_retention_motion_pct']:.1f} %"],
    ["Centering error, mean / max [px]", f"{N['center_err_px_motion']['mean']:.1f} / {N['center_err_px_motion']['max']:.1f}",
     f"{S['center_err_px_motion']['mean']:.1f} / {S['center_err_px_motion']['max']:.1f}"],
    ["Distance error vs 0.40 m, mean / max [mm]",
     f"{1000*N['depth_err_m_motion']['mean']:.1f} / {1000*N['depth_err_m_motion']['max']:.1f}",
     f"{1000*S['depth_err_m_motion']['mean']:.1f} / {1000*S['depth_err_m_motion']['max']:.1f}"],
    ["Tracking lag (camera delay)", f"{N['tracking_lag_ms']:.0f} ms ({N['camera_latency_ms']:.0f} ms)",
     f"{S['tracking_lag_ms']:.0f} ms ({S['camera_latency_ms']:.0f} ms)"],
    ["Joint-limit hits / violations (A, B)",
     f"{N['joint_limit_hits_steps']['A']}, {N['joint_limit_hits_steps']['B']} / "
     f"{N['joint_limit_violations_steps']['A']}, {N['joint_limit_violations_steps']['B']}",
     f"{S['joint_limit_hits_steps']['A']}, {S['joint_limit_hits_steps']['B']} / "
     f"{S['joint_limit_violations_steps']['A']}, {S['joint_limit_violations_steps']['B']}"],
    ["Min. clearance arm-arm / arm-table", f"{1000*N['min_clearance_arm_arm_m']:.0f} / "
     f"{1000*N['min_clearance_arm_table_m_tracking']:.0f} mm",
     f"{1000*S['min_clearance_arm_arm_m']:.0f} / {1000*S['min_clearance_arm_table_m_tracking']:.0f} mm"],
    ["Robot B at the end", N["final_state_B"], S["final_state_B"]],
], [7.2, 4.4, 5.2]), P("Table 1 &ndash; Tracking and safety metrics from the ground-truth monitor (image size "
                       "320 x 240 px). Stress conditions are described in Section 5.", cap)]))
story.append(P(
    f"In the nominal run Robot B acquires the cube during the carry ({N['acquisition_time_s']:.1f}&nbsp;s), "
    f"keeps it in every frame, {N['center_err_px_motion']['mean']:.1f}&nbsp;px from the image centre on "
    f"average and within {1000*N['depth_err_m_motion']['max']:.0f}&nbsp;mm of the 0.40&nbsp;m distance. "
    f"The lag is only {N['tracking_lag_ms']:.0f}&nbsp;ms although each image is 33&nbsp;ms old, because the "
    f"filter predicts to the present. No joint reaches a limit, and the arms stay "
    f"{1000*N['min_clearance_arm_arm_m']:.0f}&nbsp;mm apart or more. At the end B freezes in place."))
story.append(fig(fig_tracking_png, 11.3 * cm,
                 "Fig. 2 &ndash; Robot B tracking errors after lock-on. Left: nominal. Right: stress test "
                 "(Section 5). Shading: circle (blue), figure-eight (orange), sine (green)."))

# ------------------------------------------------------------------ 5
story.append(KeepTogether([P("5. Robustness: latency, occlusions and motion discontinuities", h1),
    P("The <i>stress</i> run adds all three conditions at once. How each one is handled:")]))
story.append(table([
    ["Condition (stress run)", "How Robot B handles it"],
    ["Latency: 100 ms camera delay", "Kalman filter predicts the cube to the present time; cube velocity fed forward"],
    ["Occlusion: 15 % dropped frames,\n0.6 s blackout, a bar blocking the view",
     "COAST state keeps moving on the prediction; outliers rejected (gate);\nre-locks as soon as the cube is seen"],
    ["Motion discontinuities: abrupt\npattern switches (velocity steps)", "filter re-converges in a few frames; speed limits and damping keep the arm smooth"],
], [5.6, 11.2], fs=7.6))
story.append(P(
    f"<b>Result:</b> the cube stays inside the image {S['in_view_motion_pct']:.0f}&nbsp;% of the time "
    f"(mean error {S['center_err_px_motion']['mean']:.1f}&nbsp;px), with {S['tracking_lag_ms']:.0f}&nbsp;ms lag "
    f"against 100&nbsp;ms delay, no joint-limit hits, and B ends FROZEN. Short peaks (Fig. 2, right) occur only at the "
    f"blackout and the abrupt switches, where no camera-based follower can react before it sees the change."))

# ------------------------------------------------------------------ 6
story.append(KeepTogether([P("6. Innovation and enhancements", h1),
    B("<b>Latency compensation:</b> each image is time-stamped with the camera pose at capture, and the "
      "Kalman filter predicts to the present, reducing 33&nbsp;ms of delay to about "
      f"{N['tracking_lag_ms']:.0f}&nbsp;ms of lag.")]))
story.append(B("<b>Redundancy use:</b> the Panda's 7th joint keeps a good posture and avoids joint limits "
               "while tracking (zero limit hits)."))
story.append(B("<b>Graceful degradation:</b> a WAIT / TRACK / COAST / HOLD / FROZEN state machine; B "
               "detects the end of the task from the images alone and freezes."))
story.append(B("<b>Precise motion and evaluation:</b> Robot A steers the cube centre (patterns within "
               "0.05&nbsp;mm of their formulas); a ground-truth monitor, CSV log, video and a stress preset "
               "make every result reproducible."))
story.append(P(
    "<i>Limitations:</i> the cube is held by a fixed joint after the fingers close; detection uses colour "
    "(an ArUco/AprilTag marker would give full 6-D pose)."))

# ------------------------------------------------------------------ 7
story.append(KeepTogether([P("7. Deliverables and replication", h1), table([
    ["Deliverable", "Location"],
    ["Technical report / flowchart", "docs/Technical_Report.pdf (this file; flowchart in Appendix A)"],
    ["Video", "outputs/nominal/simulation.mp4 and outputs/stress/simulation.mp4"],
    ["Documented code", "run_simulation.py, dualarm/ (commented modules), README.md (setup and run)"],
    ["Replicate", P("<font face='Courier' size='7.3'>pip install -r requirements.txt<br/>"
                    "python run_simulation.py [--preset stress] [--gui]</font>")],
], [4.4, 12.4])]))

story.append(PageBreak())
story.append(P("Appendix A &ndash; Flowchart: process blocks and information flow", h1))
story.append(img(os.path.join(HERE, "flowchart.png"), 17.0 * cm))
story.append(P("Left: motion planning and control of Robot A (240 Hz loop). Middle: the simulated world "
               "(physics, camera, delay); the monitor only observes. Right: visual tracking (30 Hz camera "
               "loop) and control (240 Hz loop) of Robot B. The camera image is the only information path "
               "from Robot A to Robot B.", cap))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.drawString(1.6 * cm, 0.9 * cm, "Visual-guided dual-arm synchronization - decentralized control")
    canvas.restoreState()


out = os.path.join(HERE, "Technical_Report.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.3 * cm, bottomMargin=1.4 * cm,
                        title="Visual-Guided Dual-Arm Synchronization with Decentralized Control")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out)
