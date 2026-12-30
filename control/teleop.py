"""Quest 3 teleoperation: WebXR controller input -> flange targets, base twist and gripper commands.

The headset only reports what the operator does (controller poses, grip, trigger, sticks, buttons). Every
limit is applied here and in server.py, on the robot side:

  clutch      a controller drives its arm only while its grip is held. Pressing grip anchors (controller pose,
              current flange pose); while held the flange target = anchor flange moved by the controller's
              displacement since the anchor (relative mode, so the operator can re-grip anywhere).
              Releasing grip freezes the arm where it is.
  workspace   each arm's target is clamped to a box in the base frame (never pulled further out if it starts outside).
  speed       server.py's servo path limits flange speed (TELEOP_LIN_MAX / TELEOP_ANG_MAX) and joint speed, keeps
              the joint-limit margin and the two-arm distance guard.
  watchdog    no message for TIMEOUT_S: arms hold, base stops (server.py checks this every control tick).
  base        left stick = translate (vx, vy), right stick x = turn (wz). While the base drives, both arm targets
              are frozen; the clutch re-anchors when the base stops, so the arms never jump.
  gripper     trigger closes (> 0.7) / opens (< 0.3) the hand.
  buttons     A = calibrate heading (operator's facing direction becomes the robot's forward)
              B or Y = stop: disengage everything until both grips are released.

Frames: WebXR 'local-floor' is x right, y up, z toward the user. The robot base is x forward, y left, z up.
Pure computation: no I/O, no ROS. server.py owns the session object and feeds it the messages.
"""
import math
import os
import time

import numpy as np

SIDES = ("left", "right")
TIMEOUT_S = 0.10              # watchdog: longest gap between headset messages
TELEOP_LIN_MAX = 0.20         # m/s flange speed (initial value from the plan; raise after testing)
if os.environ.get("TMR_SIM", "") == "mujoco":
    TELEOP_LIN_MAX = 2.0      # MuJoCo simulation only: 10x, to see how far the joint limits let it follow
TELEOP_ANG_MAX = 1.00         # rad/s flange rotation speed
SCALE = 1.0                   # controller displacement -> flange displacement
SMOOTH = 0.5                  # 0 = raw, towards 1 = heavier low-pass on the controller pose
KP = 8.0                      # 1/s, pose error -> flange velocity (on top of the velocity feed-forward)
VEL_SMOOTH = 0.6              # low-pass of the target velocity estimate (feed-forward)
HORIZON_TICKS = 1             # each joint command is reached in this many server ticks (UI jogging uses 2)
GRIP_ON, GRIP_OFF = 0.6, 0.4
TRIG_CLOSE, TRIG_OPEN = 0.7, 0.3
STICK_DEAD = 0.15
# Workspace boxes of the flange, base frame (m). Wide on purpose for the first tests; tighten for real use.
BOX = {"left": ((0.20, -0.15, 0.35), (1.20, 0.80, 1.90)),
       "right": ((0.20, -0.80, 0.35), (1.20, 0.15, 1.90))}
# xr-standard gamepad layout
B_TRIGGER, B_SQUEEZE, B_STICK, B_A, B_B = 0, 1, 3, 4, 5

R_XR2B = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # v_base = R_XR2B @ v_xr


def quat_to_mat(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not 0.5 < n < 1.5:
        raise ValueError("bad quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def project_rot(R):
    """Nearest rotation matrix (keeps the low-pass result orthonormal)."""
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def stick(v):
    """Dead zone, then rescale so the output still reaches 1."""
    a = abs(v)
    return 0.0 if a < STICK_DEAD else math.copysign((a - STICK_DEAD) / (1 - STICK_DEAD), v)


class TeleopSession:
    """State of one headset connection. feed() turns a message into commands; the caller applies them."""

    def __init__(self):
        self.R_cal = np.eye(3)                # heading calibration (rotation about base z)
        self.calibrated = False
        self.stopped = False                  # B/Y pressed: ignore input until both grips are released
        self.anchor = {s: None for s in SIDES}        # (p_ctrl, R_ctrl, p_flange, R_flange)
        self.filt = {s: None for s in SIDES}          # low-passed controller pose (p, R) in the base frame
        self.grip = {s: False for s in SIDES}
        self.closed = {s: False for s in SIDES}
        self.prev_btn = {s: [False] * 8 for s in SIDES}
        self.last_msg = 0.0
        self.n = 0
        self.vel = {s: (np.zeros(3), np.zeros(3)) for s in SIDES}   # target velocity estimate (v, w), base frame
        self.prev_tgt = {s: None for s in SIDES}                     # (t, p, R) of the previous target
        self.base_active = False

    # ---- frames
    def ctrl_in_base(self, pose):
        p = self.R_cal @ R_XR2B @ np.asarray(pose["p"], float)
        R = self.R_cal @ R_XR2B @ quat_to_mat(pose["q"])
        return p, R

    def calibrate(self, head_pose):
        """Make the operator's current facing direction the robot's forward (+x)."""
        R = R_XR2B @ quat_to_mat(head_pose["q"])
        f = R @ np.array([0.0, 0.0, -1.0])             # head looks along its -z
        yaw = math.atan2(f[1], f[0])
        self.R_cal = rot_z(-yaw)
        self.calibrated = True
        self.anchor = {s: None for s in SIDES}          # re-anchor in the new frame
        self.filt = {s: None for s in SIDES}

    # ---- main entry
    def feed(self, msg, flange_now):
        """msg: one headset message. flange_now: {side: (p(3), R(3x3)) or None}, current flange poses (FK).
        Returns {"arms": {side: (p, R) target or None}, "base": (vx, vy, wz) or None,
                 "gripper": {side: True(close)/False(open)} for changes only, "events": [...]}"""
        self.last_msg = time.time()
        self.n += 1
        out = {"arms": {s: None for s in SIDES}, "base": None, "gripper": {}, "events": []}
        hands = msg.get("hands") or {}
        # buttons first (edges)
        for s in SIDES:
            h = hands.get(s) or {}
            btn = [bool(b) for b in (h.get("buttons") or [])][:8] + [False] * 8
            prev = self.prev_btn[s]
            if btn[B_A] and not prev[B_A] and s == "right" and msg.get("head"):
                self.calibrate(msg["head"])
                out["events"].append("calibrated")
            if btn[B_B] and not prev[B_B]:
                self.stopped = True
                self.anchor = {x: None for x in SIDES}
                out["events"].append("stop")
            self.prev_btn[s] = btn[:8]
        for s in SIDES:
            g = float((hands.get(s) or {}).get("grip", 0.0))
            self.grip[s] = g > (GRIP_OFF if self.grip[s] else GRIP_ON)
        if self.stopped:
            if not any(self.grip.values()):
                self.stopped = False
                out["events"].append("resume")
            out["base"] = (0.0, 0.0, 0.0)
            return out
        # base from the sticks
        lx, ly = [stick(float(v)) for v in ((hands.get("left") or {}).get("stick") or [0, 0])[:2]]
        rx = stick(float(((hands.get("right") or {}).get("stick") or [0, 0])[0]))
        self.base_active = bool(lx or ly or rx)
        out["base"] = (-ly, -lx, -rx)          # fractions of the base limits; stick up = -1 in WebXR
        # grippers (hysteresis)
        for s in SIDES:
            t = float((hands.get(s) or {}).get("trigger", 0.0))
            want = t > TRIG_CLOSE if not self.closed[s] else t > TRIG_OPEN
            if want != self.closed[s]:
                self.closed[s] = want
                out["gripper"][s] = want
        # arms
        for s in SIDES:
            h = hands.get(s) or {}
            if not h.get("pose") or flange_now.get(s) is None:
                self.anchor[s] = None
                continue
            try:
                p, R = self.ctrl_in_base(h["pose"])
            except (ValueError, KeyError, TypeError):
                self.anchor[s] = None
                continue
            if self.filt[s] is None:
                self.filt[s] = (p, R)
            else:
                fp, fR = self.filt[s]
                self.filt[s] = (SMOOTH * fp + (1 - SMOOTH) * p, project_rot(SMOOTH * fR + (1 - SMOOTH) * R))
            p, R = self.filt[s]
            if not self.grip[s] or self.base_active:
                self.anchor[s] = None              # released (or base driving): freeze, re-anchor later
                continue
            if self.anchor[s] is None:
                fpos, frot = flange_now[s]
                self.anchor[s] = (p.copy(), R.copy(), np.array(fpos, float), np.array(frot, float))
                out["events"].append(f"engage {s}")
            p0, R0, fp0, fR0 = self.anchor[s]
            tp = fp0 + SCALE * (p - p0)
            tR = project_rot((R @ R0.T) @ fR0)
            lo, hi = BOX[s]
            tp = np.clip(tp, np.minimum(lo, fp0), np.maximum(hi, fp0))
            out["arms"][s] = (tp, tR)
        # target velocity (feed-forward for the servo): finite difference of consecutive targets, low-passed
        now = time.time()
        for s in SIDES:
            tgt = out["arms"][s]
            prev = self.prev_tgt[s]
            if tgt is None:
                self.prev_tgt[s], self.vel[s] = None, (np.zeros(3), np.zeros(3))
                continue
            if prev is not None and 0.002 < now - prev[0] < 0.2:
                dt = now - prev[0]
                v = (tgt[0] - prev[1]) / dt
                dR = tgt[1] @ prev[2].T
                ang = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))
                axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
                w = axis / (2 * math.sin(ang)) * ang / dt if ang > 1e-6 else np.zeros(3)
                v0, w0 = self.vel[s]
                self.vel[s] = (VEL_SMOOTH * v0 + (1 - VEL_SMOOTH) * v, VEL_SMOOTH * w0 + (1 - VEL_SMOOTH) * w)
            self.prev_tgt[s] = (now, tgt[0].copy(), tgt[1].copy())
        return out

    def target_velocity(self, s):
        v, w = self.vel[s]
        return v.copy(), w.copy()

    def engaged(self, s):
        return self.anchor[s] is not None

    def alive(self):
        return time.time() - self.last_msg < TIMEOUT_S
