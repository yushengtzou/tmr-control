#!/usr/bin/env python3
"""Server-rack defect inspection with the Mobile FR3 Duo in MuJoCo (scene: sim/build_server_rack.py).

One episode:
  1. Defects are injected into the rack: front status LEDs (amber, off; 'hell' adds a blinking amber) and rear
     plugs (unplugged; from 'hard' on also loose = 12 mm out). The rack's true pose, the robot's odometry bias,
     the lighting and the sensor noise are randomised by level (LEVELS).
  2. Front: the base drives to a stand in front of the rack (planned on the nominal rack pose), the right wrist
     camera looks at the ArUco label (id 7) and solvePnP gives the rack pose; the base corrects its stand. Then,
     row by row (Spine height shared), both arms move their wrist cameras in front of their half of the rack
     (left arm: rack +x half, right arm: the other) and capture 3 frames 0.3 s apart. With --planner cuarms every
     item is its own viewpoint, either arm may take it, and cuArms (cuarms.py) plans both arms jointly.
  3. Rear: arms stowed, the base drives around the rack's -x side (the door opens on +x) to the rear, localises on
     the rear label (id 8) and inspects the plugs the same way.
  4. Detection uses only the wrist images (RGB + depth), the arm kinematics and the localised rack pose:
     LED = colour of the lit pixels at the projected LED; plug = how far it sticks out of the back panel in the
     depth image (panel depth from the localised panel plane): ~0 unplugged, ~25 mm seated, ~37 mm loose.
  5. Report: per-item state vs ground truth, defect recall / false alarms, localisation error, arm-rack contacts,
     closest approach of the two arms, time.

Control is the sim backend's: arm PD + gravity compensation (mujoco_backend gains), base twist with acceleration
limit, Spine position servo at <= 50 mm/s. Both arms move at the same time (the UI allows that only in teleop).

ASSUMPTION: a wrist camera on each Franka Hand (cam_<side>_wrist, D405-like). The real robot has none.

    .venv/bin/python sim/inspect/rack_inspect.py --level easy --episodes 1 --video results_data/video/20261218/x.mp4
    .venv/bin/python sim/inspect/rack_inspect.py --eval --episodes 20 --out sim/inspect/runs/<name>
"""
import argparse
import json
import os
import sys
import time

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, SIM)
from build_server_rack import HIDDEN_GROUP, LED_RGBA, LOOSE_OUT, RACK_POS, RACK_YAW  # noqa: E402
from depth_map import OBST_GROUP  # noqa: E402
from mujoco_backend import BASE_ACC, JOINTS, KD, KP, SIDES, SPINE_JOINT, TAU_MAX  # noqa: E402

SCENE = os.path.join(SIM, "mjcf", "inspect_scene.xml")
LAYOUT = os.path.join(SIM, "mjcf", "server_rack.json")
RACK = "srack"

STOW = {  # poses.json "收納"
    "right": [0.53078, -0.58805, 0.34808, -2.43875, -0.30565, 1.10845, 0.0],
    "left": [-0.53078, -0.58805, -0.34808, -2.43875, 0.30565, 1.10845, 0.0],
}
BASE_V, BASE_W = 0.25, 0.5         # m/s, rad/s
SPINE_V = 0.05                     # m/s (Spine REST limit)
ARM_QD = 0.8                       # rad/s, peak joint speed of the min-jerk moves
DRIVE_SPINE = 0.30
CAM_W, CAM_H = 640, 480
STANDOFF = {"led": 0.26, "port": 0.22}
LOC_STANDOFF = 0.45
DOOR_LEAF = 0.40           # m, width of each front door leaf (--clutter)
DOOR_OPEN = (80.0, 125.0)  # deg from closed, drawn per leaf per episode
SCAN_Z = (1.25, 1.65)      # m, heights looked at when scanning for obstacles (--depth-map)
LOC_ARM_CLEARANCE = 0.03   # m, wanted sphere distance from the label-viewing arm to the stowed one (cuArms only)
STAND_D = [0.95, 1.05, 1.15, 1.25, 1.35]     # base-to-panel distance candidates (m)
REAR_X = -0.30                     # rear stand, lateral offset in the rack frame: keeps the stowed right elbow off the open door (+x)
IK_TOL = (0.004, np.radians(2.0))  # position (m), orientation (rad)
FRAMES, FRAME_DT = 3, 0.3
PROTRUDE = {"min": 0.008, "loose": 0.031}   # m: < min unplugged, > loose = loose
VIDEO_FPS = 15
# cuArms planner (--planner cuarms): one tick = 0.2 rad of joint motion at ARM_QD; a camera dwell lasts DWELL ticks
TICK = 0.20 / ARM_QD
SETTLE = 0.4
DWELL = int(np.ceil((SETTLE + (FRAMES - 1) * FRAME_DT + 0.05) / TICK))

LEVELS = {
    "easy": dict(rack_xy=0.0, rack_yaw=0.0, base_xy=0.0, base_yaw=0.0, depth=0.0, rgb=0.0, light=(1.0, 1.0),
                 n=(1, 1), kinds=("led_amber", "unplugged"), blink=False),
    "medium": dict(rack_xy=0.03, rack_yaw=3.0, base_xy=0.03, base_yaw=2.0, depth=0.001, rgb=2.0, light=(0.8, 1.1),
                   n=(0, 2), kinds=("led_amber", "led_off", "unplugged"), blink=False),
    "hard": dict(rack_xy=0.06, rack_yaw=6.0, base_xy=0.05, base_yaw=3.0, depth=0.002, rgb=4.0, light=(0.5, 1.2),
                 n=(0, 3), kinds=("led_amber", "led_off", "unplugged", "loose"), blink=False),
    "hell": dict(rack_xy=0.10, rack_yaw=10.0, base_xy=0.08, base_yaw=5.0, depth=0.003, rgb=8.0, light=(0.3, 1.3),
                 n=(1, 4), kinds=("led_amber", "led_off", "unplugged", "loose", "led_blink"), blink=True),
}


# ----------------------------------------------------------------------------------------- small geometry helpers
def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def T(R, p):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


def pose2d(x, y, yaw):
    return T(rot_z(yaw), [x, y, 0.0])


def yaw_of(M):
    return float(np.arctan2(M[1, 0], M[0, 0]))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def xf(M, p):
    return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4)


# ----------------------------------------------------------------------------------------- the simulated robot
class Rig:
    RENDER = True          # False in control/inspect/robot_rig.py: on the robot the images come from the cameras

    def __init__(self, seed=0, video=None, clutter=False):
        self.clutter = clutter
        if clutter:     # things the rack model does not have: two front door leaves and a hanging cable (reset() places them)
            spec = mujoco.MjSpec.from_file(SCENE)
            for name in ("door_l", "door_r"):
                b = spec.worldbody.add_body(name=f"obst_{name}", mocap=True, pos=[0, 0, -5])
                b.add_geom(name=f"obst_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[DOOR_LEAF / 2, 0.008, 0.95],
                           pos=[DOOR_LEAF / 2, 0, 0], rgba=[0.25, 0.27, 0.3, 1], contype=1, conaffinity=15,
                           group=OBST_GROUP)
            b = spec.worldbody.add_body(name="obst_cable", mocap=True, pos=[0, 0, -5])
            b.add_geom(name="obst_cable", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.012, 0.2, 0],
                       rgba=[0.9, 0.5, 0.1, 1], contype=1, conaffinity=15, group=OBST_GROUP)
            self.m = spec.compile()
        else:
            self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.ik = mujoco.MjData(self.m)           # planning copy: believed base pose, estimated rack pose
        m = self.m
        with open(LAYOUT) as fh:
            self.layout = json.load(fh)
        self.qa = {s: np.array([m.jnt_qposadr[m.joint(f"{s}_{j}").id] for j in JOINTS]) for s in SIDES}
        self.va = {s: np.array([m.jnt_dofadr[m.joint(f"{s}_{j}").id] for j in JOINTS]) for s in SIDES}
        self.act = {s: np.array([m.actuator(f"{s}_{j}").id for j in JOINTS]) for s in SIDES}
        self.lo = {s: m.jnt_range[[m.joint(f"{s}_{j}").id for j in JOINTS], 0] + 0.05 for s in SIDES}
        self.hi = {s: m.jnt_range[[m.joint(f"{s}_{j}").id for j in JOINTS], 1] - 0.05 for s in SIDES}
        sj = m.joint(SPINE_JOINT)
        self.sp_q, self.sp_v, self.sp_act = m.jnt_qposadr[sj.id], m.jnt_dofadr[sj.id], m.actuator("spine").id
        self.sp_range = m.jnt_range[sj.id]
        self.bq = [m.jnt_qposadr[m.joint(n).id] for n in ("base_x", "base_y", "base_yaw")]
        self.bact = [m.actuator(n).id for n in ("base_x", "base_y", "base_yaw")]
        self.cam = {s: m.camera(f"cam_{s}_wrist").id for s in SIDES}
        self.cam_body = {s: m.cam_bodyid[self.cam[s]] for s in SIDES}
        self.rack_body = m.body(RACK).id
        self.rack_nominal = (m.body_pos[self.rack_body].copy(), m.body_quat[self.rack_body].copy())
        self.light0 = m.light_diffuse.copy()
        # geom sets
        gname = [m.geom(i).name for i in range(m.ngeom)]
        self.led_geom = {n[len(RACK) + 5:]: i for i, n in enumerate(gname) if n.startswith(f"{RACK}_led_")}
        self.plug_geoms = {}
        for i, n in enumerate(gname):
            if n.startswith(f"{RACK}_plug_"):
                port, var = n[len(RACK) + 6:].rsplit("_", 2)[0:2]
                self.plug_geoms.setdefault(port, {}).setdefault(var, []).append(i)
        self.arm_geoms = {s: {i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(f"{s}_fr3v2_")
                              and m.geom_contype[i]} for s in SIDES}
        self.rack_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == self.rack_body and m.geom_contype[i]}
        self.chassis_geoms = {i for i in range(m.ngeom) if m.geom_contype[i] == 8}
        self.obst_geoms = {i for i, n in enumerate(gname) if n.startswith("obst_")}
        self.obst = None                          # DepthMap when --depth-map
        self.near_pairs = [(a, b) for a in self.arm_geoms["left"] for b in self.arm_geoms["right"]
                           if any(k in m.body(m.geom_bodyid[a]).name for k in ("link5", "link6", "link7", "hand", "finger"))
                           and any(k in m.body(m.geom_bodyid[b]).name for k in ("link5", "link6", "link7", "hand", "finger"))]
        # renderers
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[HIDDEN_GROUP] = 0
        if self.RENDER:
            self.r_rgb = mujoco.Renderer(m, CAM_H, CAM_W)
            self.r_dep = mujoco.Renderer(m, CAM_H, CAM_W)
            self.r_dep.enable_depth_rendering()
        fy = (CAM_H / 2) / np.tan(np.radians(m.cam_fovy[self.cam["left"]]) / 2)
        self.K = np.array([[fy, 0, (CAM_W - 1) / 2], [0, fy, (CAM_H - 1) / 2], [0, 0, 1.0]])   # pixel centres
        self.video = video
        self.rng = np.random.default_rng(seed)
        self.cu = None                            # CuPlanner when --planner cuarms
        self.lg = None                            # PanelMatcher when --localiser lightglue (front face only)
        self.traj = None

    # ---- episode setup
    def reset(self, level, rng):
        m, d = self.m, self.d
        L = LEVELS[level]
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        for s in SIDES:
            d.qpos[self.qa[s]] = STOW[s]
        d.qpos[self.sp_q] = DRIVE_SPINE
        # true rack pose = nominal + error
        dxy = rng.uniform(-1, 1, 2) * L["rack_xy"]
        dyaw = np.radians(rng.uniform(-1, 1) * L["rack_yaw"])
        p0, q0 = self.rack_nominal
        m.body_pos[self.rack_body] = p0 + [dxy[0], dxy[1], 0]
        m.body_quat[self.rack_body] = [np.cos((RACK_YAW + dyaw) / 2), 0, 0, np.sin((RACK_YAW + dyaw) / 2)]
        # odometry bias: believed = bias o true
        b = np.r_[rng.uniform(-1, 1, 2) * L["base_xy"], np.radians(rng.uniform(-1, 1) * L["base_yaw"])]
        self.bias = pose2d(*b)
        m.light_diffuse[:] = self.light0 * rng.uniform(*L["light"])
        self.noise = (L["depth"], L["rgb"])
        # defects
        self.gt = {k: "ok" for k in self.led_geom}
        self.gt.update({k: "seated" for k in self.plug_geoms})
        n = int(rng.integers(L["n"][0], L["n"][1] + 1))
        items = list(self.gt)
        rng.shuffle(items)
        for it in items[:n]:
            if it in self.led_geom:
                kinds = [k for k in L["kinds"] if k.startswith("led_")]
                self.gt[it] = {"led_amber": "amber", "led_off": "off", "led_blink": "blink"}[rng.choice(kinds)]
            else:
                kinds = [k for k in L["kinds"] if k in ("unplugged", "loose")]
                self.gt[it] = str(rng.choice(kinds))
        self.blink = [k for k, v in self.gt.items() if v == "blink"]
        self.blink_phase = rng.uniform(0, 1)
        for k, i in self.led_geom.items():
            st = self.gt[k]
            m.geom_rgba[i] = LED_RGBA["amber" if st == "blink" else st]
        for port, var in self.plug_geoms.items():
            show = self.gt[port]
            for v, ids in var.items():
                for i in ids:
                    m.geom_group[i] = 0 if v == show else HIDDEN_GROUP
        # controller state
        self.q_ref = {s: d.qpos[self.qa[s]].copy() for s in SIDES}
        self.qd_ref = {s: np.zeros(7) for s in SIDES}
        self.seg = {s: None for s in SIDES}
        self.traj = None
        self.sp_ref, self.sp_target = DRIVE_SPINE, DRIVE_SPINE
        self.twist, self.base_v = np.zeros(3), np.zeros(3)
        self.stats = {"arm_rack_contact_steps": 0, "arm_rack_max_force": 0.0, "chassis_rack_contact_steps": 0,
                      "arm_arm_min_dist": 9.0, "arm_arm_contact_steps": 0, "contact_pairs": {}}
        if self.clutter:    # drawn last, so the rack pose and defects of a seed are the same with and without clutter
            Rk = T(rot_z(RACK_YAW + dyaw), m.body_pos[self.rack_body])
            fy = self.layout["markers"]["front"]["panel_y"] + 0.012
            self.clutter_gt = {}
            for name, sx in (("door_l", 1.0), ("door_r", -1.0)):      # leaf hinged at the rack's front corner
                th = np.radians(rng.uniform(*DOOR_OPEN))
                dirw = Rk[:3, :3] @ np.array([-sx * np.cos(th), np.sin(th), 0.0])
                i = m.body_mocapid[m.body(f"obst_{name}").id]
                d.mocap_pos[i] = xf(Rk, [sx * 0.405, fy, 1.05])
                a = np.arctan2(dirw[1], dirw[0])
                d.mocap_quat[i] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
                self.clutter_gt[name] = round(float(np.degrees(th)), 1)
            cx, cy, cz = rng.uniform(-0.3, 0.3), fy + rng.uniform(0.06, 0.14), rng.uniform(1.25, 1.6)
            i = m.body_mocapid[m.body("obst_cable").id]
            d.mocap_pos[i], d.mocap_quat[i] = xf(Rk, [cx, cy, cz]), [1, 0, 0, 0]
            self.clutter_gt["cable_xyz"] = [round(float(x), 3) for x in (cx, cy, cz)]
            self.stats.update(arm_obstacle_contact_steps=0, chassis_obstacle_contact_steps=0)
        if self.obst is not None:
            self.obst.reset()
        mujoco.mj_forward(m, d)
        self.next_frame = 0.0
        self.last_view = {s: np.zeros((CAM_H, CAM_W, 3), np.uint8) for s in SIDES}
        self.caption = []
        self.phase = ""

    # ---- state as the robot believes it
    def base_true(self):
        return pose2d(*(self.d.qpos[self.bq]))

    def base_belief(self):
        return self.bias @ self.base_true()

    def rack_true(self):
        p = self.d.xpos[self.rack_body]
        return T(self.d.xmat[self.rack_body].reshape(3, 3), p)

    def rack_nominal_T(self):
        return T(rot_z(RACK_YAW), [RACK_POS[0], RACK_POS[1], 0.0])

    # ---- control + physics
    def step(self, n=1):
        m, d = self.m, self.d
        dt = m.opt.timestep
        for _ in range(n):
            t = d.time
            if self.traj is not None:            # timed multi-arm plan (cuArms): piecewise linear per tick
                t0, Q = self.traj
                x = (t - t0) / TICK
                k = int(np.clip(np.floor(x), 0, len(Q[0]) - 2))
                u = float(np.clip(x - k, 0.0, 1.0))
                for i, s in enumerate(SIDES):
                    self.q_ref[s] = Q[i][k] + (Q[i][k + 1] - Q[i][k]) * u
                    self.qd_ref[s] = (Q[i][k + 1] - Q[i][k]) / TICK if x < len(Q[0]) - 1 else np.zeros(7)
            for s in SIDES:
                sg = self.seg[s]
                if sg is not None:
                    q0, q1, t0, dur = sg
                    u = min(1.0, (t - t0) / dur)
                    p, v = min_jerk(u)
                    self.q_ref[s] = q0 + (q1 - q0) * p
                    self.qd_ref[s] = (q1 - q0) * v / dur if u < 1 else np.zeros(7)
                    if u >= 1:
                        self.seg[s] = None
                qa, va = self.qa[s], self.va[s]
                tau = KP * (self.q_ref[s] - d.qpos[qa]) + KD * (self.qd_ref[s] - d.qvel[va]) + d.qfrc_bias[va]
                d.ctrl[self.act[s]] = np.clip(tau, -TAU_MAX, TAU_MAX)
            dv = np.clip(self.twist - self.base_v, -np.array(BASE_ACC) * dt, np.array(BASE_ACC) * dt)
            self.base_v = self.base_v + dv
            yaw = d.qpos[self.bq[2]]
            c, sn = np.cos(yaw), np.sin(yaw)
            vx, vy, wz = self.base_v
            d.ctrl[self.bact[0]], d.ctrl[self.bact[1]], d.ctrl[self.bact[2]] = c * vx - sn * vy, sn * vx + c * vy, wz
            err = self.sp_target - self.sp_ref
            self.sp_ref += np.clip(err, -SPINE_V * dt, SPINE_V * dt)
            d.ctrl[self.sp_act] = self.sp_ref
            d.qfrc_applied[self.sp_v] = d.qfrc_bias[self.sp_v]
            for k in self.blink:          # 2 Hz, 50 % duty
                on = ((t * 2 + self.blink_phase) % 1.0) < 0.5
                m.geom_rgba[self.led_geom[k]] = LED_RGBA["amber" if on else "off"]
            mujoco.mj_step(m, d)
            if int(round(d.time / dt)) % 10 == 0:
                self._monitor()
            if self.video is not None and d.time >= self.next_frame:
                self.next_frame += 1.0 / VIDEO_FPS
                self.video.frame(self)

    def _monitor(self):
        m, d, st = self.m, self.d, self.stats
        arm = self.arm_geoms["left"] | self.arm_geoms["right"]
        hit_rack = hit_chassis = hit_arm = False
        for c in d.contact[:d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if (g1 in arm and g2 in self.rack_geoms) or (g2 in arm and g1 in self.rack_geoms):
                hit_rack = True
            if (g1 in self.chassis_geoms and g2 in self.rack_geoms) or (g2 in self.chassis_geoms and g1 in self.rack_geoms):
                hit_chassis = True
            if (g1 in self.arm_geoms["left"] and g2 in self.arm_geoms["right"]) or \
               (g2 in self.arm_geoms["left"] and g1 in self.arm_geoms["right"]):
                hit_arm = True
        if hit_rack:
            st["arm_rack_contact_steps"] += 1
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 in arm and c.geom2 in self.rack_geoms) or (c.geom2 in arm and c.geom1 in self.rack_geoms):
                    f = np.zeros(6)
                    mujoco.mj_contactForce(m, d, i, f)
                    st["arm_rack_max_force"] = max(st["arm_rack_max_force"], float(abs(f[0])))
                    key = f"{self.phase} | {m.geom(c.geom1).name} - {m.geom(c.geom2).name}"
                    st["contact_pairs"][key] = st["contact_pairs"].get(key, 0) + 1
        st["chassis_rack_contact_steps"] += hit_chassis
        if self.obst_geoms:
            ha = hc = False
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                o, r = (g1, g2) if g1 in self.obst_geoms else (g2, g1)
                if o not in self.obst_geoms:
                    continue
                if r in arm:
                    ha = True
                    key = f"{self.phase} | {m.geom(r).name} - {m.geom(o).name}"
                    st["contact_pairs"][key] = st["contact_pairs"].get(key, 0) + 1
                elif r in self.chassis_geoms:
                    hc = True
            st["arm_obstacle_contact_steps"] += ha
            st["chassis_obstacle_contact_steps"] += hc
        st["arm_arm_contact_steps"] += hit_arm
        if int(round(d.time * 100)) % 10 == 0:     # 10 Hz: closest approach of the two forearms/hands
            fromto = np.zeros(6)
            for a, b in self.near_pairs:
                dist = mujoco.mj_geomDistance(m, d, a, b, 0.3, fromto)
                st["arm_arm_min_dist"] = min(st["arm_arm_min_dist"], float(dist))

    def wait(self, cond, timeout):
        t_end = self.d.time + timeout
        while self.d.time < t_end:
            self.step(20)
            if cond():
                return True
        return False

    # ---- motions
    def move_arms(self, goals, settle=0.4):
        dur = 0.0
        for s, q in goals.items():
            q0 = self.q_ref[s].copy()
            dq = np.max(np.abs(np.asarray(q) - q0))
            dur = max(dur, 1.875 * dq / ARM_QD, 0.6)
        for s, q in goals.items():
            self.seg[s] = (self.q_ref[s].copy(), np.asarray(q, float), self.d.time, dur)
        self.wait(lambda: all(self.seg[s] is None for s in goals), dur + 2.0)
        self.step(int(settle / self.m.opt.timestep))

    def move_spine(self, h):
        self.sp_target = float(np.clip(h, *self.sp_range))
        self.wait(lambda: abs(self.sp_ref - self.sp_target) < 1e-4 and abs(self.d.qvel[self.sp_v]) < 2e-3, 30.0)

    def drive(self, goal, tol=(0.01, np.radians(0.5)), timeout=60.0, turn_first=False):
        """Drive the BELIEVED base pose to goal (x, y, yaw), world frame."""
        gx, gy, gyaw = goal

        def ctrl():
            B = self.base_belief()
            e = np.array([gx - B[0, 3], gy - B[1, 3]])
            eb = rot_z(-yaw_of(B))[:2, :2] @ e
            ey = wrap(gyaw - yaw_of(B))
            dist = np.linalg.norm(e)
            if turn_first and dist > 0.05:     # face the goal first, drive, then turn to the final yaw
                ey = wrap(np.arctan2(e[1], e[0]) - yaw_of(B))
                eb = eb if abs(ey) < 0.2 else eb * 0
            v = np.clip(1.2 * eb, -BASE_V, BASE_V)
            if np.linalg.norm(v) > BASE_V:
                v *= BASE_V / np.linalg.norm(v)
            w = np.clip(1.5 * ey, -BASE_W, BASE_W)
            self.twist = np.array([v[0], v[1], w])
            return dist < tol[0] and abs(wrap(gyaw - yaw_of(B))) < tol[1]

        t_end = self.d.time + timeout
        ok = False
        while self.d.time < t_end:
            if ctrl() and np.linalg.norm(self.base_v) < 0.01:
                ok = True
                break
            self.step(10)
        self.twist = np.zeros(3)
        self.step(300)
        return ok

    # ---- planning model (believed base, estimated rack)
    def _ik_sync(self, spine):
        ik, d = self.ik, self.d
        ik.qpos[:] = d.qpos
        B = self.base_belief()
        ik.qpos[self.bq] = [B[0, 3], B[1, 3], yaw_of(B)]
        ik.qpos[self.sp_q] = spine
        return ik

    def solve_ik(self, side, p_cam, R_cam, spine, q_seed, iters=250):
        """Wrist camera pose (world, believed frame; MuJoCo camera axes) -> arm joints. DLS with a posture term."""
        m, ik = self.m, self.ik
        qa, va = self.qa[side], self.va[side]
        ik.qpos[qa] = q_seed
        ik.qpos[self.sp_q] = spine
        cid, bid = self.cam[side], self.cam_body[side]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q_home = np.array(STOW[side])
        for _ in range(iters):
            mujoco.mj_kinematics(m, ik)
            mujoco.mj_comPos(m, ik)
            mujoco.mj_camlight(m, ik)          # camera poses are not part of mj_kinematics
            p = ik.cam_xpos[cid]
            R = ik.cam_xmat[cid].reshape(3, 3)
            ep = p_cam - p
            er = 0.5 * sum(np.cross(R[:, i], R_cam[:, i]) for i in range(3))
            if np.linalg.norm(ep) < IK_TOL[0] * 0.25 and np.linalg.norm(er) < IK_TOL[1] * 0.25:
                break
            mujoco.mj_jac(m, ik, jp, jr, p, bid)
            J = np.vstack([jp[:, va], jr[:, va]])
            e = np.r_[ep, er * 0.5]
            Jw = J * np.r_[1, 1, 1, 0.5, 0.5, 0.5][:, None]
            lam = 1e-3
            JJ = Jw @ Jw.T + lam * np.eye(6)
            dq = Jw.T @ np.linalg.solve(JJ, e)
            N = np.eye(7) - np.linalg.pinv(Jw) @ Jw
            dq += N @ (0.05 * (q_home - ik.qpos[qa]))
            ik.qpos[qa] = np.clip(ik.qpos[qa] + np.clip(dq, -0.2, 0.2), self.lo[side], self.hi[side])
        mujoco.mj_kinematics(m, ik)
        mujoco.mj_comPos(m, ik)
        mujoco.mj_camlight(m, ik)
        p, R = ik.cam_xpos[cid], ik.cam_xmat[cid].reshape(3, 3)
        e_p = float(np.linalg.norm(p_cam - p))
        e_r = float(np.linalg.norm(0.5 * sum(np.cross(R[:, i], R_cam[:, i]) for i in range(3))))
        return ik.qpos[qa].copy(), e_p, e_r

    def collides(self, q, spine, rack_est, margin=0.01):
        """Any arm-rack or arm-arm contact for these arm joints in the planning model (estimated rack pose)."""
        m, ik = self.m, self.ik
        self._ik_sync(spine)
        for s, qs in q.items():
            ik.qpos[self.qa[s]] = qs
        saved = m.body_pos[self.rack_body].copy(), m.body_quat[self.rack_body].copy()
        self._set_rack_pose(rack_est)
        arm = self.arm_geoms["left"] | self.arm_geoms["right"]
        ids = np.fromiter(arm, int)
        gm = m.geom_margin[ids].copy()
        m.geom_margin[ids] = max(margin, 0.0)   # MuJoCo reports only pairs closer than the geom margin
        mujoco.mj_kinematics(m, ik)
        mujoco.mj_collision(m, ik)
        m.geom_margin[ids] = gm
        m.body_pos[self.rack_body], m.body_quat[self.rack_body] = saved
        if self.field_clearance() < max(margin, 0.0):
            return True
        for c in ik.contact[:ik.ncon]:
            g1, g2 = c.geom1, c.geom2
            if c.dist < margin and ((g1 in arm and g2 in self.rack_geoms) or (g2 in arm and g1 in self.rack_geoms) or
                                  (g1 in self.arm_geoms["left"] and g2 in self.arm_geoms["right"]) or
                                  (g2 in self.arm_geoms["left"] and g1 in self.arm_geoms["right"])):
                return True
        return False

    def field_clearance(self, q=None, spine=None, base=None):
        """Clearance (m) of the arms' sphere model to the sensed obstacles (depth_map.py); inf without a map. With
        arguments: for these arm joints / Spine height / believed base pose (x, y, yaw); without: the planning copy
        as it stands."""
        f = self.obst.field() if self.obst is not None and self.obst.active else None
        if f is None:
            return np.inf
        m, ik = self.m, self.ik
        if spine is not None:
            self._ik_sync(spine)
            for s, qs in (q or {}).items():
                ik.qpos[self.qa[s]] = qs
            if base is not None:
                ik.qpos[self.bq] = base
            mujoco.mj_kinematics(m, ik)
        geo = self.cu.geo
        geo.set_field(f)
        out = np.inf
        for s in SIDES:
            r = geo.arm[s]["root"]
            geo.set_root(s, ik.xmat[r].reshape(3, 3), ik.xpos[r])
            out = min(out, geo.field_clearance(s, geo.spheres(s, ik.qpos[self.qa[s]][None])).item())
        return out

    def _set_rack_pose(self, M):
        m = self.m
        m.body_pos[self.rack_body] = M[:3, 3]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, M[:3, :3].flatten())
        m.body_quat[self.rack_body] = q

    # ---- sensing
    def capture(self, side):
        """RGB (uint8) + depth (m, along the optical axis) from a wrist camera, with the level's sensor noise."""
        self.r_rgb.update_scene(self.d, self.cam[side], self.opt)
        rgb = self.r_rgb.render().copy()
        self.r_dep.update_scene(self.d, self.cam[side], self.opt)
        dep = self.r_dep.render().copy()
        sd, sr = self.noise
        if sr:
            rgb = np.clip(rgb + self.rng.normal(0, sr, rgb.shape), 0, 255).astype(np.uint8)
        if sd:
            dep = dep + self.rng.normal(0, sd, dep.shape)
        if self.obst is not None:
            self.obst.integrate(self, side, dep)
        return rgb, dep

    def cam_pose_belief(self, side):
        """World(believed) <- MuJoCo camera frame, from the base belief and the measured joints."""
        self._ik_sync(self.d.qpos[self.sp_q])
        mujoco.mj_kinematics(self.m, self.ik)
        mujoco.mj_comPos(self.m, self.ik)
        mujoco.mj_camlight(self.m, self.ik)
        c = self.cam[side]
        return T(self.ik.cam_xmat[c].reshape(3, 3), self.ik.cam_xpos[c].copy())


# ----------------------------------------------------------------------------------------- detection
CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])


def project(K, Tc, pw):
    """World point -> pixel (u, v) and depth z, for a MuJoCo camera at pose Tc (world <- cam)."""
    pc = CV_FROM_MJ @ (Tc[:3, :3].T @ (np.asarray(pw) - Tc[:3, 3]))
    return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2], pc[2]


def localise(rig, side, marker, frames):
    """Rack pose (believed world) from the ArUco label in the wrist images; None if not seen. With --localiser
    lightglue the front face has no label: the pose comes from matching the server fronts (lg_localise.py)."""
    if rig.lg is not None and marker is rig.layout["markers"]["front"]:
        r = rig.lg.localise(frames, rig.rng)
        if r is None:
            return None
        yaw, x, y = r
        yaw_plane = panel_yaw(rig, marker, frames, T(rot_z(yaw), [x, y, 0.0]))
        if yaw_plane is not None and abs(wrap(yaw_plane - yaw)) < np.radians(5):
            # keep the matched panel centre where it is, turn about it
            c = np.array(marker["center"], float)
            pm = T(rot_z(yaw), [x, y, 0.0])[:3, :3] @ c + [x, y, 0.0]
            yaw = yaw_plane
            x, y = (pm - rot_z(yaw) @ c)[:2]
        return T(rot_z(yaw), [x, y, 0.0])
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    obj = np.array(marker["corners_tl_tr_br_bl"], np.float64)
    poses = []
    for rgb, _, Tc in frames:
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None or marker["id"] not in ids.ravel():
            continue
        k = list(ids.ravel()).index(marker["id"])
        img = corners[k][0].astype(np.float64)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.001)
        img = cv2.cornerSubPix(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), img.astype(np.float32), (3, 3), (-1, -1),
                               crit).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, rig.K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R_cv, _ = cv2.Rodrigues(rvec)
        poses.append(Tc @ T(CV_FROM_MJ, np.zeros(3)) @ T(R_cv, tvec.ravel()))
    if not poses:
        return None
    # The rack stands on the floor: keep x, y, yaw. Anchor on the measured label centre and take only the yaw from
    # PnP; the rack origin is 1.45 m below the label, so its roll/pitch error must not move the origin.
    c = np.array(marker["center"], float)
    pm = np.mean([xf(P, c) for P in poses], axis=0)
    yaw = np.arctan2(np.mean([np.sin(yaw_of(P)) for P in poses]), np.mean([np.cos(yaw_of(P)) for P in poses]))
    # The label alone gives yaw to ~1-2 deg; the 0.6 m blanking panel around it, fitted as a plane in the depth
    # image, gives the panel normal much better. Keep the label yaw if the fit does not have enough support.
    yaw_plane = panel_yaw(rig, marker, frames, T(rot_z(yaw), pm - rot_z(yaw) @ c))
    if yaw_plane is not None and abs(wrap(yaw_plane - yaw)) < np.radians(5):
        yaw = yaw_plane
    o = pm - rot_z(yaw) @ c
    return T(rot_z(yaw), [o[0], o[1], 0.0])


def panel_yaw(rig, marker, frames, rack_guess):
    """Rack yaw from a plane fitted to the blanking panel (|x| 0.06..0.26 m, 8 cm tall) in the depth images."""
    pts = []
    zc = marker["center"][2]
    y = marker["panel_y"]
    for _, dep, Tc in frames:
        for xs in ((-0.26, -0.06), (0.06, 0.26)):
            q = [xf(rack_guess, [x, y, z]) for x in xs for z in (zc - 0.035, zc + 0.035)]
            uv = np.array([project(rig.K, Tc, p)[:2] for p in q])
            u0, v0 = np.floor(uv.min(0)).astype(int) + 2
            u1, v1 = np.ceil(uv.max(0)).astype(int) - 2
            u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, CAM_W - 1), min(v1, CAM_H - 1)
            if u1 - u0 < 5 or v1 - v0 < 5:
                continue
            us, vs = np.meshgrid(np.arange(u0, u1, 2), np.arange(v0, v1, 2))
            z = dep[vs, us].ravel()
            pc = np.stack([(us.ravel() - rig.K[0, 2]) / rig.K[0, 0] * z, (vs.ravel() - rig.K[1, 2]) / rig.K[1, 1] * z, z], 1)
            pw = (Tc[:3, :3] @ (CV_FROM_MJ @ pc.T)).T + Tc[:3, 3]
            pts.append(pw)
    if not pts:
        return None
    P = np.concatenate(pts)
    # keep points near the plane the label pose predicts (an arm or cable in view is far off it), then fit
    n0 = rack_guess[:3, :3] @ np.array(marker["normal"], float)
    P = P[np.abs((P - xf(rack_guess, [0, y, zc])) @ n0) < 0.015]
    if len(P) < 200:
        return None
    for _ in range(2):                                   # plane fit, then drop outliers (> 5 mm) and refit
        cen = P.mean(0)
        n = np.linalg.svd(P - cen)[2][2]
        r = np.abs((P - cen) @ n)
        P = P[r < max(0.005, 3 * np.median(r))]
    nl = np.array(marker["normal"], float)
    if n @ (rack_guess[:3, :3] @ nl) < 0:
        n = -n
    return float(np.arctan2(n[1], n[0]) - np.arctan2(nl[1], nl[0]))


def classify_led(rig, frames, p_world, search=6):
    states = []
    rois = []
    for rgb, _, Tc in frames:
        u, v, z = project(rig.K, Tc, p_world)
        r = int(max(6, 0.006 * rig.K[0, 0] / z) + search)
        u0, v0 = int(round(u)), int(round(v))
        win = rgb[max(0, v0 - r):v0 + r + 1, max(0, u0 - r):u0 + r + 1]
        rois.append((u0, v0, r))
        if win.size == 0:
            states.append("unseen")
            continue
        hsv = cv2.cvtColor(win, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        lit = hsv[(hsv[:, 2] > 150) & (hsv[:, 1] > 110)]
        if len(lit) < 4:
            states.append("off")
            continue
        h = np.median(lit[:, 0])
        states.append("ok" if 35 <= h <= 95 else "amber" if 5 <= h <= 30 else "other")
    if "amber" in states or "other" in states:
        st = "amber"
    elif "ok" in states:
        st = "ok"
    elif all(s == "unseen" for s in states):
        st = "unseen"
    else:
        st = "off"
    return st, {"frames": states}, rois


def classify_plug(rig, frames, port, rack_est, search=6):
    """Protrusion of the plug from the surface its socket is on (layout 'pos', on the local back-panel surface), in
    the depth image, against that plane placed by the localised rack pose. The panel around the ports has cut-outs
    at other depths, so the surroundings are not used as reference."""
    x, y, z = port["pos"]
    hx, hd, hz = port["half"]
    n_w = rack_est[:3, :3] @ np.array(port["normal"], float)      # outward normal (world)
    p_w = xf(rack_est, [x, y, z])
    vals, rois = [], []
    for _, dep, Tc in frames:
        u, v, zc = project(rig.K, Tc, p_w)
        f = rig.K[0, 0]
        rw, rh = int(hx * f / zc) + search, int(hz * f / zc) + search
        u0, v0 = int(round(u)), int(round(v))
        rois.append((u0, v0, rw, rh))
        us, vs = np.meshgrid(np.arange(u0 - rw, u0 + rw + 1), np.arange(v0 - rh, v0 + rh + 1))
        inside = (us >= 0) & (us < CAM_W) & (vs >= 0) & (vs < CAM_H)
        if inside.sum() < 10:
            continue
        us, vs = us[inside], vs[inside]
        d_meas = dep[vs, us]
        # depth of the panel plane along each pixel's ray (MuJoCo depth = distance along the optical axis)
        rays_cv = np.stack([(us - rig.K[0, 2]) / f, (vs - rig.K[1, 2]) / f, np.ones_like(us, float)], 1)
        rays_w = (Tc[:3, :3] @ (CV_FROM_MJ @ rays_cv.T)).T
        o = Tc[:3, 3]
        den = rays_w @ n_w
        t = ((p_w - o) @ n_w) / den
        prot = (t - d_meas) * np.abs(den)                              # distance off the panel along its normal
        # Only the plug's own footprint (70 %, tolerates ~2 mm of localisation error): around a socket in a
        # cut-out the panel lip already stands 10-20 mm proud of the socket plane. 30th percentile: the cable leaving
        # the plug toward the camera covers up to ~40 % of the footprint and stands further out.
        foot = (np.abs(us - u) <= 0.7 * hx * f / zc) & (np.abs(vs - v) <= 0.7 * hz * f / zc)
        if foot.sum() < 10:
            continue
        vals.append(float(np.percentile(prot[foot], 30)))
    if not vals:
        return "unseen", {"protrusion_mm": None}, rois
    pr = float(np.median(vals))
    st = "unplugged" if pr < PROTRUDE["min"] else "loose" if pr > PROTRUDE["loose"] else "seated"
    return st, {"protrusion_mm": round(pr * 1000, 1)}, rois


# ----------------------------------------------------------------------------------------- the task
def cam_target(rack_est, center, normal, standoff):
    n = rack_est[:3, :3] @ np.asarray(normal, float)
    c = xf(rack_est, center)
    zc = n                                   # camera looks along -z = into the panel
    up = np.array([0, 0, 1.0])
    yc = up - (up @ zc) * zc
    yc /= np.linalg.norm(yc)
    xc = np.cross(yc, zc)
    return c + n * standoff, np.stack([xc, yc, zc], 1)


def clusters(layout, face):
    """Viewpoints: items grouped by row (Spine height) and by the arm whose half of the rack they are in."""
    if face == "front":
        items = {k: ("led", v["pos"]) for k, v in layout["leds"].items()}
        rows = {"A": ("srv_low", "srv_mid"), "B": ("srv_top",)}
        normal = [0, 1, 0]
        left_is = lambda x: x > 0          # noqa: E731  robot faces -y_rack: its left is +x_rack
    else:
        items = {k: ("port", v["pos"]) for k, v in layout["ports"].items()}
        rows = {"A": ("srv_low",), "B": ("srv_top",)}
        normal = [0, -1, 0]
        left_is = lambda x: x < 0          # noqa: E731
    out = []
    for row, servers in rows.items():
        for side in SIDES:
            its = [k for k, (_, p) in items.items() if k.split(".")[0] in servers and left_is(p[0]) == (side == "left")]
            if not its:
                continue
            P = np.array([items[k][1] for k in its])
            out.append({"row": row, "side": side, "items": its, "kind": items[its[0]][0],
                        "center": P.mean(0).tolist(), "normal": normal})
    return out


def stand_pose(rack_est, face, D, layout):
    """Believed-world base pose for inspecting `face` from distance D (base origin to panel plane)."""
    if face == "front":
        y_panel = max(s["front_y"] for s in layout["servers"].values())
        p, yaw_r = [0.0, y_panel + D, 0.0], -np.pi / 2       # robot +x along rack -y
    else:
        y_panel = min(s["lo"][1] for s in layout["servers"].values() if s["has_back"])
        p, yaw_r = [REAR_X, y_panel - D, 0.0], np.pi / 2
    w = xf(rack_est, p)
    return np.array([w[0], w[1], wrap(yaw_of(rack_est) + yaw_r)])


PATH_MARGIN = 0.015


def path_clear(rig, goals, rack_est, n=16):
    """Joint-space straight line from the current references to goals (all arms at once), checked at n samples."""
    q0 = {s: rig.q_ref[s].copy() for s in goals}
    sp = rig.sp_ref
    for k in range(1, n + 1):
        u = k / n
        if rig.collides({s: q0[s] + (np.asarray(goals[s]) - q0[s]) * u for s in goals}, sp, rack_est, PATH_MARGIN):
            return False
    return True


def rrt_connect(rig, side, q_start, q_goal, fixed, rack_est, iters=2500, step=0.25, res=0.05, seed=0):
    """Joint-space RRT-Connect for one arm (the other arm held at `fixed`), then shortcut smoothing."""
    rng = np.random.default_rng(seed)
    other = [s for s in SIDES if s != side][0]
    sp = rig.sp_ref

    def free(q):
        return not rig.collides({side: q, other: fixed}, sp, rack_est, PATH_MARGIN)

    def edge(a, b):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / res)))
        return all(free(a + (b - a) * k / n) for k in range(1, n + 1))

    if not free(q_goal):
        return None
    if edge(q_start, q_goal):
        return [q_goal]
    lo, hi = rig.lo[side], rig.hi[side]
    A, B = [(q_start, -1)], [(q_goal, -1)]

    def nearest(tree, q):
        return int(np.argmin([np.linalg.norm(n[0] - q) for n in tree]))

    def extend(tree, q):
        i = nearest(tree, q)
        qn = tree[i][0]
        d = q - qn
        dist = np.linalg.norm(d)
        qe = q if dist <= step else qn + d * step / dist
        if edge(qn, qe):
            tree.append((qe, i))
            return qe, dist <= step
        return None, False

    def path(tree, i):
        out = []
        while i >= 0:
            out.append(tree[i][0])
            i = tree[i][1]
        return out

    for it in range(iters):
        q = rng.uniform(lo, hi)
        qa, _ = extend(A, q)
        if qa is not None:
            while True:                                   # connect B toward the new node
                qb, reached = extend(B, qa)
                if qb is None:
                    break
                if reached:
                    pa, pb = path(A, len(A) - 1), path(B, len(B) - 1)
                    wps = pa[::-1] + pb
                    if A[0][0] is not q_start:            # trees were swapped: reverse
                        wps = wps[::-1]
                    for _ in range(60):                   # shortcut smoothing
                        if len(wps) < 3:
                            break
                        i, j = sorted(rng.choice(len(wps), 2, replace=False))
                        if j - i > 1 and edge(wps[i], wps[j]):
                            wps = wps[:i + 1] + wps[j:]
                    return wps[1:]
        A, B = B, A
    return None


def safe_move(rig, goals, rack_est, log):
    """Move both arms together if the straight joint-space path is clear; else one arm at a time, each on a straight
    line or an RRT-Connect path; the last resort (logged as an error) is an unchecked move."""
    goals = {s: np.asarray(q, float) for s, q in goals.items()}
    if path_clear(rig, goals, rack_est):
        rig.move_arms(goals)
        return "together"
    for order in (("left", "right"), ("right", "left")):
        order = [s for s in order if s in goals]
        plans, cur = {}, {s: rig.q_ref[s].copy() for s in SIDES}
        for s in order:
            other = [o for o in SIDES if o != s][0]
            wps = rrt_connect(rig, s, cur[s], goals[s], cur[other], rack_est)
            if wps is None:
                plans = None
                break
            plans[s] = wps
            cur[s] = goals[s]
        if plans:
            for s in order:
                for q in plans[s]:
                    rig.move_arms({s: q}, settle=0.05)
            rig.step(300)
            return "sequential " + "-".join(f"{s}:{len(plans[s])}" for s in order)
    rig.move_arms(goals)
    log["errors"].append(f"{rig.phase}: no collision-free path found, moved anyway")
    return "unchecked"


def plan_face(rig, rack_est, face, base_belief_pose=None):
    """IK for every viewpoint of a face from a base pose; returns rows -> spine, joint goals; or None."""
    cl = clusters(rig.layout, face)
    plan = {}
    for row in sorted({c["row"] for c in cl}):
        cs = [c for c in cl if c["row"] == row]
        zc = np.mean([c["center"][2] for c in cs])
        best = None
        for spine in np.clip(np.arange(zc - 1.05, zc - 0.45, 0.05), *rig.sp_range):
            goals, cost, ok = {}, 0.0, True
            rig._ik_sync(spine)
            if base_belief_pose is not None:
                rig.ik.qpos[rig.bq] = base_belief_pose
            for c in cs:
                found = False
                for so in (STANDOFF[c["kind"]], STANDOFF[c["kind"]] + 0.05):
                    p, R = cam_target(rack_est, c["center"], c["normal"], so)
                    q, ep, er = rig.solve_ik(c["side"], p, R, spine, np.array(STOW[c["side"]]))
                    if ep < IK_TOL[0] and er < IK_TOL[1]:
                        goals[c["side"]] = (q, c, so)
                        cost += ep + 0.05 * er + 0.01 * np.linalg.norm(q - STOW[c["side"]])
                        found = True
                        break
                if not found:
                    ok = False
                    break
            if ok and not rig.collides({s: g[0] for s, g in goals.items()}, spine, rack_est):
                if best is None or cost < best[0]:
                    best = (cost, float(spine), goals)
        if best is None:
            return None
        plan[row] = {"spine": best[1], "goals": best[2]}
    return plan


def choose_stand(rig, rack_est, face):
    for D in STAND_D:
        pose = stand_pose(rack_est, face, D, rig.layout)
        plan = plan_face(rig, rack_est, face, base_belief_pose=pose)
        if plan is not None:
            return D, pose, plan
    return None, None, None


def look_at(cam_pos, target):
    """MuJoCo camera rotation looking from cam_pos at target, image up = world up."""
    zc = cam_pos - target
    zc = zc / np.linalg.norm(zc)
    up = np.array([0, 0, 1.0])
    yc = up - (up @ zc) * zc
    yc /= np.linalg.norm(yc)
    return np.stack([np.cross(yc, zc), yc, zc], 1)


def localise_view(rig, rack_est, face, aim=0.0, standoff=LOC_STANDOFF):
    """A collision-free wrist-camera view of the rack label: try each arm, Spine heights and lateral offsets of the
    camera toward that arm's side (the label is at the rack centre line, between the two arms). `aim` moves the
    point looked at along the panel (m), `standoff` is the camera distance; returns (side, marker, (cost, spine, q,
    target)) or (side, marker, None)."""
    mk = rig.layout["markers"]["front" if face == "front" else "rear"]
    n = rack_est[:3, :3] @ np.array(mk["normal"], float)
    lat = np.cross([0, 0, 1.0], n)                     # horizontal, along the panel
    c = xf(rack_est, mk["center"]) + lat * aim
    order = ("right", "left") if face == "front" else ("left", "right")   # rear: right arm is next to the open door
    fallback = None
    for side in order:
        best = None
        for off in (0.0, 0.08, 0.16):
            for sgn in (1, -1):
                p = c + n * standoff + lat * off * sgn
                R = look_at(p, c)
                for spine in np.clip(np.arange(mk["center"][2] - 1.0, mk["center"][2] - 0.4, 0.05), *rig.sp_range):
                    rig._ik_sync(spine)
                    q, ep, er = rig.solve_ik(side, p, R, spine, np.array(STOW[side]))
                    if ep < 0.01 and er < np.radians(4):
                        q_all = {s: np.array(STOW[s]) for s in SIDES}
                        q_all[side] = q
                        short = 0.0
                        if rig.cu is not None:        # the planner's sphere model must accept the goal too
                            rig.cu.setup(rig, rack_est, spine)
                            other = [x for x in SIDES if x != side][0]
                            env, arm = rig.cu.goal_clearance(side, q, q_all[other])
                            if min(env, arm) < 0.01:
                                continue
                            arm += rig.cu.CA.ARM_MARGIN           # sphere distance to the stowed arm
                            short = max(0.0, LOC_ARM_CLEARANCE - arm)
                            rig._ik_sync(spine)
                        if not rig.collides(q_all, spine, rack_est, PATH_MARGIN):
                            # below LOC_ARM_CLEARANCE only if nothing else is reachable
                            cost = ep + 0.02 * off + ((1.0 + short) if short > 0 else 0.0)
                            if best is None or cost < best[0]:
                                best = (cost, spine, q, c)
            if best is not None and best[0] < 1.0:
                return side, mk, best
        if best is not None and (fallback is None or best[0] < fallback[2][0]):
            fallback = (side, mk, best)
    return fallback or (order[0], mk, None)


def inspect_face(rig, face, rack_est, log, D):
    def grab(side, mk, lv):
        rig.move_spine(lv[1])
        safe_move(rig, {side: lv[2]}, rack_est, log)
        frames = []
        for _ in range(FRAMES):
            rgb, dep = rig.capture(side)
            frames.append((rgb, dep, rig.cam_pose_belief(side)))
            rig.last_view[side] = rgb
            rig.step(int(FRAME_DT / rig.m.opt.timestep))
        safe_move(rig, {s: np.array(STOW[s]) for s in SIDES}, rack_est, log)
        return frames

    est = localise_face(rig, face, rack_est, log, grab)
    if est is None:
        skip_face(rig, face, log)
        return rack_est
    rack_est = est
    # correct the stand for the localised rack, then plan the viewpoints from where the base really is
    pose = stand_pose(rack_est, face, D, rig.layout)
    B = rig.base_belief()
    if np.hypot(*(pose[:2] - B[:2, 3])) > 0.02 or abs(wrap(pose[2] - yaw_of(B))) > np.radians(1.5):
        rig.phase = f"{face}: correct stand"
        correct_stand(rig, pose)
    plan = plan_face(rig, rack_est, face)
    if plan is None:
        log["errors"].append(f"{face}: no feasible viewpoints from the stand")
        return rack_est
    for row in sorted(plan):
        rig.phase = f"{face}: row {row}"
        P = plan[row]
        rig.move_spine(P["spine"])
        log.setdefault("moves", []).append(safe_move(rig, {s: g[0] for s, g in P["goals"].items()}, rack_est, log))
        frames = {s: [] for s in P["goals"]}
        for _ in range(FRAMES):
            for s in P["goals"]:
                rgb, dep = rig.capture(s)
                frames[s].append((rgb, dep, rig.cam_pose_belief(s)))
            rig.step(int(FRAME_DT / rig.m.opt.timestep))
        for s, (_, c, so) in P["goals"].items():
            view = frames[s][-1][0].copy()
            for it in c["items"]:
                if c["kind"] == "led":
                    st, info, rois = classify_led(rig, frames[s], xf(rack_est, rig.layout["leds"][it]["pos"]))
                    u, v, r = rois[-1]
                    cv2.rectangle(view, (u - r, v - r), (u + r, v + r), (255, 255, 0), 1)
                else:
                    st, info, rois = classify_plug(rig, frames[s], rig.layout["ports"][it], rack_est)
                    if rois:
                        u, v, rw, rh = rois[-1]
                        cv2.rectangle(view, (u - rw, v - rh), (u + rw, v + rh), (255, 255, 0), 1)
                bad = st not in ("ok", "seated")
                cv2.putText(view, f"{it.split('.')[-1]}:{st}", (u - 30, v - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 60, 60) if bad else (60, 255, 60), 1, cv2.LINE_AA)
                log["items"][it] = {"pred": st, "gt": rig.gt[it], **info, "arm": s, "standoff": so}
            rig.last_view[s] = view
        rig.step(200)
    safe_move(rig, {s: np.array(STOW[s]) for s in SIDES}, rack_est, log)
    rig.move_spine(DRIVE_SPINE)
    return rack_est


# Label views tried in turn: (aim along the panel m, camera standoff m). Before the label is seen the rack pose is the
# map's, off by up to ~10 cm, which can put the label at the image edge: step back for a wider view, then look to
# either side.
LOC_TRIES = ((0.0, LOC_STANDOFF), (0.0, 0.65), (0.12, 0.55), (-0.12, 0.55))


def localise_face(rig, face, rack_est, log, grab, tag=""):
    """Localise the rack on `face`'s label, retrying from the LOC_TRIES views; `grab(side, marker, view)` moves the
    arm there, returns the frames and stows. Logs the result; returns the rack pose or None."""
    tried = 0
    for aim, so in LOC_TRIES:
        side, mk, lv = localise_view(rig, rack_est, face, aim, so)
        if lv is None:
            continue
        tried += 1
        rig.phase = f"{face}: localise{tag}" + (f" (retry {tried - 1})" if tried > 1 else "")
        frames = grab(side, mk, lv)
        est = localise(rig, side, mk, frames) if frames else None
        if est is None:
            why = f"panel not matched {rig.lg.last}" if rig.lg is not None and face == "front" else "label not found"
            log["errors"].append(f"{face} localise: {why} (aim {aim:+.2f} m, standoff {so:.2f} m)")
            continue
        tr = np.linalg.inv(rig.bias) @ est            # estimate expressed in the true world
        R = rig.rack_true()
        if R is None:                                 # on the robot there is no truth to compare with
            log["localisation"][face] = {"tries": tried, "rack_xy_yaw": [round(float(est[0, 3]), 4), round(float(est[1, 3]), 4),
                                                                         round(float(yaw_of(est)), 4)]}
        else:
            log["localisation"][face] = {"err_xy_mm": round(1000 * float(np.linalg.norm(tr[:2, 3] - R[:2, 3])), 1),
                                         "err_yaw_deg": round(float(np.degrees(abs(wrap(yaw_of(tr) - yaw_of(R))))), 2),
                                         "tries": tried}
        if rig.lg is not None and face == "front":
            log["localisation"][face].update(method="lightglue", **rig.lg.last)
        return est
    log["localisation"][face] = "failed"
    return None


def skip_face(rig, face, log):
    """The rack was not localised: inspecting from the map pose risks the arms hitting it and reading the wrong
    place, so every item on this face is reported unseen."""
    rig.phase = f"{face}: not localised, skipped"
    log["errors"].append(f"{face}: rack not localised, face skipped")
    for items in row_items(rig.layout, face).values():
        for k, *_ in items:
            log["items"][k] = {"pred": "unseen", "gt": rig.gt[k], "reason": "not localised"}
    rig.move_spine(DRIVE_SPINE)


def approach(rig, pose, back=0.40, turn_first=False):
    """Drive to a stand facing the rack: reach a point `back` m behind it at the final yaw (turning there, where the
    stowed arms have room), then straight in."""
    pre = np.asarray(pose[:2]) - back * np.array([np.cos(pose[2]), np.sin(pose[2])])
    rig.drive((pre[0], pre[1], pose[2]), tol=(0.03, np.radians(2)), turn_first=turn_first)
    rig.drive(pose)


def correct_stand(rig, pose, back=0.30):
    """Move to a corrected stand: straight back out along the current heading, then approach()."""
    B = rig.base_belief()
    yaw = yaw_of(B)
    out = B[:2, 3] - back * np.array([np.cos(yaw), np.sin(yaw)])
    rig.drive((out[0], out[1], yaw), tol=(0.03, np.radians(2)))
    approach(rig, pose, back=back)


SWEEP_MARGIN = 0.08     # m, kept between the rack and the robot's turning circle (arms stowed)
UNLOCALISED_MARGIN = 0.20   # m: before the rack is localised its pose is only the map's (plus odometry error), so the
                            # first approach stops this much short of the stand; localise there, then drive in


def sweep_radius(rig):
    """Largest horizontal distance from the base origin to any robot collision geom (bounding spheres), arms stowed,
    Spine at DRIVE_SPINE: the circle the robot needs free to turn in place."""
    m = rig.m
    dd = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, dd, m.key("home").id)
    for s in SIDES:
        dd.qpos[rig.qa[s]] = STOW[s]
    dd.qpos[rig.sp_q] = DRIVE_SPINE
    mujoco.mj_kinematics(m, dd)
    c = dd.qpos[rig.bq[:2]]
    return max(np.linalg.norm(dd.geom_xpos[g][:2] - c) + m.geom_rbound[g] for g in range(m.ngeom)
               if m.geom_bodyid[g] not in (0, rig.rack_body) and (m.geom_contype[g] or m.geom_conaffinity[g]))


def rack_aabb(rig):
    """Rack collision boxes, axis-aligned bounds in the rack frame: (xmin, xmax, ymin, ymax)."""
    m = rig.m
    P = []
    for g in rig.rack_geoms:
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        full = np.array([[a, b, cc] for a in (-1, 1) for b in (-1, 1) for cc in (-1, 1)]) * m.geom_size[g]
        P.append(full @ R.reshape(3, 3).T + m.geom_pos[g])
    P = np.concatenate(P)
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()


def drive_around(rig, rack_est, pose_r, extra=0.0):
    """Front stand -> rear stand around the rack's -x side. Turning only happens where the whole turning circle
    (arms stowed) clears the rack by SWEEP_MARGIN; afterwards the base only translates, at the final yaw:
    back off -> turn in place -> sideways along -x -> behind the rear stand -> straight in."""
    R = sweep_radius(rig) + SWEEP_MARGIN + extra
    xmin, _, _, ymax = rack_aabb(rig)
    yaw_r = pose_r[2]
    B = rig.base_belief()
    cur = np.linalg.inv(rack_est) @ B
    st = np.linalg.inv(rack_est) @ T(rot_z(pose_r[2]), [pose_r[0], pose_r[1], 0.0])
    y_back, x_side = ymax + R, xmin - R
    y_rear = st[1, 3] - 0.30
    pts = [((cur[0, 3], y_back), yaw_of(B)),        # straight back, keep heading
           ((cur[0, 3], y_back), yaw_r),            # turn in place
           ((x_side, y_back), yaw_r),
           ((x_side, y_rear), yaw_r),
           ((st[0, 3], y_rear), yaw_r)]
    for (x, y), yaw in pts:
        w = xf(rack_est, [x, y, 0.0])
        rig.drive((w[0], w[1], yaw), tol=(0.03, np.radians(2)))
    rig.drive(pose_r)



def run_episode(rig, level, seed):
    rng = np.random.default_rng(seed)
    rig.rng = np.random.default_rng(seed + 1000)
    rig.reset(level, rng)
    t0 = time.time()
    log = {"level": level, "seed": seed, "gt_defects": {k: v for k, v in rig.gt.items() if v not in ("ok", "seated")},
           "items": {}, "localisation": {}, "errors": [], "planner": "cuarms" if rig.cu else "baseline", "cuarms": []}
    insp = inspect_face_cu if rig.cu else inspect_face
    rack_est = rig.rack_nominal_T()
    # front
    D, pose, _ = choose_stand(rig, rack_est, "front")
    rig.phase = "drive to front"
    pose_safe = stand_pose(rack_est, "front", D + UNLOCALISED_MARGIN, rig.layout)
    approach(rig, pose_safe, back=0.5, turn_first=True)
    rack_est = insp(rig, "front", rack_est, log, D)
    # around the -x side of the rack to the rear (the door is open on the +x side)
    Dr, pose_r, _ = choose_stand(rig, rack_est, "rear")
    rig.phase = "drive to rear"
    if log["localisation"].get("front") == "failed":   # still the map pose: keep the same extra distance as above
        drive_around(rig, rack_est, stand_pose(rack_est, "rear", Dr + UNLOCALISED_MARGIN, rig.layout),
                     extra=UNLOCALISED_MARGIN)
    else:
        drive_around(rig, rack_est, pose_r)
    rack_est = insp(rig, "rear", rack_est, log, Dr)
    log["sim_time_s"] = round(rig.d.time, 1)
    log["wall_time_s"] = round(time.time() - t0, 1)
    log["stats"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rig.stats.items()}
    if rig.clutter:
        log["clutter"] = rig.clutter_gt
    score(log, rig)
    return log


def score(log, rig):
    items = log["items"]
    tp = fp = fn = typ = miss_unseen = 0
    for k, gt in rig.gt.items():
        pred = items.get(k, {}).get("pred", "unseen")
        gt_bad = gt not in ("ok", "seated")
        gt_cls = "amber" if gt == "blink" else gt
        pr_bad = pred not in ("ok", "seated", "unseen")
        if pred == "unseen":
            miss_unseen += gt_bad                     # a defect never looked at is a miss too, counted apart
            continue
        if gt_bad and pr_bad:
            tp += 1
            typ += pred == gt_cls
        elif gt_bad:
            fn += 1
        elif pr_bad:
            fp += 1
    correct = sum(items.get(k, {}).get("pred") == ("amber" if v == "blink" else v) for k, v in rig.gt.items())
    log["score"] = {"items": len(rig.gt), "correct": int(correct), "tp": tp, "fn": fn, "fp": fp, "type_ok": typ,
                    "unseen_defects": miss_unseen, "unseen": sum(k not in items or items[k]["pred"] == "unseen" for k in rig.gt)}


# ----------------------------------------------------------------------------------------- cuArms planner
class CuPlanner:
    """cuArms (sim/inspect/cuarms.py) for the two arms at a fixed stand and Spine height: per-arm roadmaps built
    once and reused, per-problem validity masks on the GPU, greedy Hungarian skeletons, LaCAM/PIBT search with a
    GPU conflict table, batched shortcutting; then every plan is replayed in MuJoCo against the full collision
    meshes before it is executed (the paper's independent validator)."""

    def __init__(self, rig, n_skel=6):
        import cuarms
        self.CA = cuarms
        self.n_skel = n_skel
        self.geo = cuarms.TorchGeometry(rig.m, rig.d, SIDES, JOINTS)
        t = time.perf_counter()
        self.rm = {s: cuarms.Roadmap(self.geo, s, rig.lo[s], rig.hi[s], np.array(STOW[s]), seed=i)
                   for i, s in enumerate(SIDES)}
        self.build_s = round(time.perf_counter() - t, 2)

    def setup(self, rig, rack_est, spine):
        m, ik = rig.m, rig.ik
        rig._ik_sync(spine)
        saved = m.body_pos[rig.rack_body].copy(), m.body_quat[rig.rack_body].copy()
        rig._set_rack_pose(rack_est)
        mujoco.mj_kinematics(m, ik)
        m.body_pos[rig.rack_body], m.body_quat[rig.rack_body] = saved
        for s in SIDES:
            r = self.geo.arm[s]["root"]
            self.geo.set_root(s, ik.xmat[r].reshape(3, 3), ik.xpos[r])
        g = sorted(rig.rack_geoms)
        assert all(m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX for i in g)
        self.geo.set_env(ik.geom_xpos[g], ik.geom_xmat[g].reshape(-1, 3, 3), m.geom_size[g])
        self.geo.set_field(rig.obst.field() if rig.obst is not None and rig.obst.active else None)

    def goal_clearance(self, side, q, other_q):
        """Planner-model clearance of a goal configuration: to the rack, and to the other arm at other_q (m).
        Call setup() first."""
        other = [s for s in SIDES if s != side][0]
        env = float(self.geo.env_clearance(side, np.asarray(q)[None]).item())
        arm = float(self.geo.pair_clearance(side, self.geo.spheres(side, np.asarray(q)[None]),
                                            other, self.geo.spheres(other, np.asarray(other_q)[None])).item())
        return env, arm - self.CA.ARM_MARGIN

    def validate(self, rig, plan, rack_est, sub=10):
        """Replay at <= 0.02 rad steps in MuJoCo (meshes): no arm-rack or arm-arm contact."""
        Q = plan.padded()
        for k in range(len(Q[0]) - 1):
            for j in range(sub):
                u = j / sub
                if rig.collides({s: Q[i][k] + (Q[i][k + 1] - Q[i][k]) * u for i, s in enumerate(SIDES)},
                                rig.sp_ref, rack_est, margin=0.0):
                    return False
        return True

    def plan(self, rig, rack_est, options, label, views=None):
        """options: task -> {side: joint goal}; views: (task, side) -> (camera position, target, target radius), the
        line of sight the other arm must stay out of during that dwell. Plans from the current arm references through the tasks (a camera
        dwell each) back to STOW. Returns (plan, skeleton, info) or (None, None, info)."""
        CA = self.CA
        t0 = time.perf_counter()
        self.setup(rig, rack_est, rig.sp_ref)
        rng = np.random.default_rng(len(rig.caption) + int(rig.d.time * 1000))
        spaces = {s: CA.Space(self.rm[s]) for s in SIDES}
        info = {"label": label, "tasks": len(options)}
        try:
            start, nodes = {}, {}
            for s in SIDES:
                sp = spaces[s]
                st = sp.connect(np.asarray(rig.q_ref[s]), self.rm[s].stow_i, rng)
                if st is None or not sp.node_ok[self.rm[s].stow_i]:
                    info["error"] = f"{s}: start or stow not valid/connected"
                    return None, None, info
                start[s] = st
            opts = {}
            for task, o in options.items():
                for s, q in o.items():
                    n = spaces[s].connect(np.asarray(q), start[s], rng)
                    if n is not None:
                        nodes[(task, s)] = n
                        opts.setdefault(task, {})[s] = np.asarray(q)
            if set(opts) != set(options):
                info["error"] = f"no roadmap connection for {sorted(set(options) - set(opts))}"
                return None, None, info
            info["setup_s"] = round(time.perf_counter() - t0, 3)
            sks = CA.skeletons(opts, {s: np.asarray(rig.q_ref[s]) for s in SIDES}, n=self.n_skel,
                               seed=int(rng.integers(1 << 30)))
            sols = []
            for k, sk in enumerate(sks):
                agents = [CA.Agent(s, spaces[s], start[s],
                                   [(nodes[(t, s)], DWELL, t) for t in sk[s]] + [(self.rm[s].stow_i, 0, "stow")],
                                   views=[CA.view_spheres(*views[(t, s)]) if views and (t, s) in views else None
                                          for t in sk[s]] + [None])
                          for s in SIDES]
                cu = CA.CuArms(self.geo, agents, seed=k)
                seq = cu.solve(time_limit=3.0)
                if seq is None:
                    continue
                p0 = CA.Plan.from_states(agents, seq)
                J0, mk0 = p0.cost(TICK)
                if "t_first_s" not in info:
                    info["t_first_s"] = round(time.perf_counter() - t0, 3)
                    info["search_first"] = {"explored": cu.stats["explored"], "conflict_tables": cu.stats["conflict_calls"],
                                            "conflict_s": round(cu.stats["conflict_s"], 3),
                                            "search_s": round(cu.stats["search_s"], 3)}
                pf, rinfo = CA.refine(self.geo, agents, p0, TICK, budget=0.3, seed=k)
                Jf, mkf = pf.cost(TICK)
                sols.append((Jf, k, sk, pf, {"J0": round(J0, 2), "makespan0_s": round(mk0, 2), "Jf": round(Jf, 2),
                                             "makespanf_s": round(mkf, 2), "refine_rounds": rinfo["rounds"]}))
            info["skeletons"], info["solved"] = len(sks), len(sols)
            for Jf, k, sk, pf, si in sorted(sols, key=lambda x: x[0]):
                if self.validate(rig, pf, rack_est):
                    info.update(si, skeleton=k, assign={s: list(v) for s, v in sk.items()},
                                total_s=round(time.perf_counter() - t0, 3))
                    return pf, sk, info
                info["rejected_by_validator"] = info.get("rejected_by_validator", 0) + 1
            info["error"] = "no valid plan"
            return None, None, info
        finally:
            for sp in spaces.values():
                sp.close()


def cam_position(rig, side, q, spine):
    """Wrist camera position (believed world) for arm joints q at a Spine height."""
    rig._ik_sync(spine)
    rig.ik.qpos[rig.qa[side]] = q
    mujoco.mj_kinematics(rig.m, rig.ik)
    mujoco.mj_comPos(rig.m, rig.ik)
    mujoco.mj_camlight(rig.m, rig.ik)
    return rig.ik.cam_xpos[rig.cam[side]].copy()


def play(rig, plan, sk):
    """Execute a timed plan; capture FRAMES images during each dwell. Returns task -> [(rgb, depth, T_cam)]."""
    Q = plan.padded()
    t0 = rig.d.time
    rig.seg = {s: None for s in SIDES}
    rig.traj = (t0, Q)
    ev = sorted((t0 + s0 * TICK + SETTLE + f * FRAME_DT, side, sk[side][k])
                for i, side in enumerate(SIDES) for (k, s0, _) in plan.dwell[i] if k < len(sk[side]) for f in range(FRAMES))
    frames = {}
    dt = rig.m.opt.timestep
    for te, side, task in ev:
        if te > rig.d.time:
            rig.step(max(1, int(round((te - rig.d.time) / dt))))
        rgb, dep = rig.capture(side)
        frames.setdefault(task, []).append((rgb, dep, rig.cam_pose_belief(side)))
        rig.last_view[side] = rgb
    t_end = t0 + (len(Q[0]) - 1) * TICK
    if t_end > rig.d.time:
        rig.step(int(round((t_end - rig.d.time) / dt)) + 1)
    rig.traj = None
    for i, s in enumerate(SIDES):
        rig.q_ref[s], rig.qd_ref[s] = Q[i][-1].copy(), np.zeros(7)
    rig.step(int(0.3 / dt))
    return frames


def row_items(layout, face):
    """Rows of items (one Spine height each): {row: [(key, kind, pos, normal)]}."""
    if face == "front":
        src, kind, rows, normal = layout["leds"], "led", {"A": ("srv_low", "srv_mid"), "B": ("srv_top",)}, [0, 1, 0]
    else:
        src, kind, rows, normal = layout["ports"], "port", {"A": ("srv_low",), "B": ("srv_top",)}, [0, -1, 0]
    return {r: [(k, kind, v["pos"], normal) for k, v in src.items() if k.split(".")[0] in servers]
            for r, servers in rows.items()}


def row_options(rig, rack_est, items, min_clr=0.010, good_clr=0.030):
    """Spine height and, per item, the joint goal of each arm that can view it: IK from two seeds (the arm's own
    stowed pose and the other arm's), a few camera standoffs and sideways offsets; kept only if MuJoCo finds no
    contact with the other arm stowed and the planner's spheres clear the rack by min_clr. The scheduler, not a
    fixed left/right split, then decides which arm takes which item."""
    cu = rig.cu
    zc = np.mean([it[2][2] for it in items])
    best = None
    for spine in np.clip(np.arange(zc - 1.05, zc - 0.45, 0.1), *rig.sp_range):
        cu.setup(rig, rack_est, spine)
        rig._ik_sync(spine)
        opts, cost = {}, 0.0
        for key, kind, pos, normal in items:
            o = {}
            if kind == "port":     # camera 2 cm above the port: head-on, the cable end reads as a 46 mm protrusion
                pos = np.asarray(pos, float) + [0.0, 0.0, 0.02]
            lat_dir = rack_est[:3, :3] @ np.array([1.0, 0, 0])
            for s in SIDES:
                other = [x for x in SIDES if x != s][0]
                found = None
                for so in (STANDOFF[kind], STANDOFF[kind] + 0.05):
                    for lat in (0.0, 0.03, -0.03):
                        p, R = cam_target(rack_est, pos, normal, so)
                        p = p + lat_dir * lat
                        for seed in (STOW[s], STOW[other]):
                            q, ep, er = rig.solve_ik(s, p, R, spine, np.array(seed))
                            if ep > IK_TOL[0] or er > IK_TOL[1]:
                                continue
                            clr = min(cu.goal_clearance(s, q, np.array(STOW[other])))
                            if clr < min_clr or (found is not None and clr <= found[2]):
                                continue
                            if rig.collides({s: q, other: np.array(STOW[other])}, spine, rack_est, PATH_MARGIN):
                                continue
                            found = (q, so, clr)
                            if clr >= good_clr:
                                break
                        if found is not None and found[2] >= good_clr:
                            break
                    if found is not None and found[2] >= good_clr:
                        break
                if found is not None:
                    o[s] = found[:2]
            if not o:
                break
            opts[key] = o
            cost += min(np.linalg.norm(q - STOW[s]) for s, (q, _) in o.items()) - 0.3 * (len(o) - 1)
        if len(opts) == len(items) and (best is None or cost < best[0]):
            best = (cost, float(spine), opts)
    return (None, None) if best is None else (best[1], best[2])


def scan_face(rig, face, rack_est, log):
    """Look at the space beside the rack opening with the wrist depth cameras before any arm reaches in: from near
    the centre line, 0.6 m or more out, toward each side at two heights. What the rack model does not explain becomes
    an obstacle for the planner (depth_map.py). One view at a time, each planned with what the earlier views found;
    the arm from the far side is tried first, since its elbow stays near the centre line."""
    cu = rig.cu
    rig.obst.start(rack_est)
    rig.phase = f"{face}: scan for obstacles"
    mk = rig.layout["markers"][face]
    ny, y0 = mk["normal"][1], mk["panel_y"]
    info = {"views": 0, "voxels": 0}
    inv = np.linalg.inv(rack_est)
    for z in SCAN_Z:
        for sx in (1, -1):
            tgt = xf(rack_est, [sx * 0.40, y0 + ny * 0.22, z])
            done = False
            for spine in np.clip(np.arange(0.35, 1.0, 0.1), *rig.sp_range):
                cu.setup(rig, rack_est, spine)
                rootx = {s: xf(inv, rig.ik.xpos[cu.geo.arm[s]["root"]])[0] for s in SIDES}
                for s in sorted(SIDES, key=lambda s: rootx[s] * sx):          # far-side arm first
                    other = [x for x in SIDES if x != s][0]
                    for cx, cy in ((0.05, 0.60), (0.12, 0.60), (0.0, 0.65), (0.12, 0.70), (0.05, 0.80), (0.12, 0.90)):
                        p = xf(rack_est, [sx * cx, y0 + ny * cy, z])
                        q, ep, er = rig.solve_ik(s, p, look_at(p, tgt), spine, np.array(STOW[s]))
                        if ep > 0.01 or er > np.radians(4):
                            continue
                        if min(cu.goal_clearance(s, q, np.array(STOW[other]))) < 0.02:
                            continue
                        if rig.collides({s: q, other: np.array(STOW[other])}, spine, rack_est, PATH_MARGIN):
                            continue
                        rig.move_spine(spine)
                        plan, sk, pinfo = cu.plan(rig, rack_est, {"scan": {s: q}}, f"{face} scan {sx:+d}@{z}",
                                                  views={("scan", s): (p, tgt, 0.05)})
                        log["cuarms"].append(pinfo)
                        if plan is not None:
                            play(rig, plan, sk)
                            info["views"] += 1
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
    if info["views"] < 2 * len(SCAN_Z):
        log["errors"].append(f"{face} scan: {info['views']} of {2 * len(SCAN_Z)} views reached")
    info["voxels"] = int(rig.obst.occupied().sum())
    log.setdefault("depth_map", {})[face] = info


def clear_stand(rig, face, rack_est, D, log, margin=0.03):
    """Nearest stand distance >= D at which the stowed arms clear the sensed obstacles by `margin` at every Spine
    height; None = none does, stay where the base is (0.20 m further out than D, where the scan was made)."""
    spines = np.linspace(rig.sp_range[0], rig.sp_range[1], 5)
    stow = {s: np.array(STOW[s]) for s in SIDES}
    pick = None
    for Dc in [d for d in STAND_D if d >= D - 1e-6]:
        pose = stand_pose(rack_est, face, Dc, rig.layout)
        if min(rig.field_clearance(stow, sp, pose) for sp in spines) >= margin:
            pick = Dc
            break
    log["depth_map"][face]["stand_D"] = pick
    if pick is None:
        log["errors"].append(f"{face}: no stand clears the sensed obstacles, staying back")
    return pick


def inspect_face_cu(rig, face, rack_est, log, D):
    """inspect_face with cuArms planning every arm motion; same sensing and classification."""
    cu = rig.cu
    def grab(side, mk, lv):
        rig.move_spine(lv[1])
        view = {("loc", side): (cam_position(rig, side, lv[2], lv[1]), lv[3], 0.10)}
        plan, sk, info = cu.plan(rig, rack_est, {"loc": {side: lv[2]}}, f"{face} localise", views=view)
        log["cuarms"].append(info)
        if plan is not None:
            frames = play(rig, plan, sk).get("loc", [])
        else:
            log["errors"].append(f"{face} localise: cuArms {info.get('error')}; fallback")
            safe_move(rig, {side: lv[2]}, rack_est, log)
            frames = []
            for _ in range(FRAMES):
                rgb, dep = rig.capture(side)
                frames.append((rgb, dep, rig.cam_pose_belief(side)))
                rig.step(int(FRAME_DT / rig.m.opt.timestep))
            safe_move(rig, {s: np.array(STOW[s]) for s in SIDES}, rack_est, log)
        return frames

    if rig.obst is not None:
        rig.obst.reset()                      # mapping starts once this face is localised
    est = localise_face(rig, face, rack_est, log, grab, " (cuArms)")
    if est is None:
        skip_face(rig, face, log)
        return rack_est
    rack_est = est
    if rig.obst is not None:
        # look before moving in: the stand planned from the rack model may put the stowed arms into an open door
        scan_face(rig, face, rack_est, log)
        D = clear_stand(rig, face, rack_est, D, log)
    pose = stand_pose(rack_est, face, D, rig.layout) if D is not None else None
    B = rig.base_belief()
    if pose is not None and (np.hypot(*(pose[:2] - B[:2, 3])) > 0.02 or abs(wrap(pose[2] - yaw_of(B))) > np.radians(1.5)):
        rig.phase = f"{face}: correct stand"
        correct_stand(rig, pose)
    for row, items in sorted(row_items(rig.layout, face).items()):
        rig.phase = f"{face}: row {row} (cuArms)"
        rig._ik_sync(rig.sp_ref)
        spine, opts = row_options(rig, rack_est, items)
        if spine is None:
            log["errors"].append(f"{face} row {row}: no feasible viewpoints")
            continue
        rig.move_spine(spine)
        pos = {k: p for k, _, p, _ in items}
        views = {(k, s): (cam_position(rig, s, q, spine), xf(rack_est, pos[k]), 0.04)
                 for k, o in opts.items() for s, (q, _) in o.items()}
        plan, sk, info = cu.plan(rig, rack_est, {k: {s: q for s, (q, _) in o.items()} for k, o in opts.items()},
                                 f"{face} row {row}", views=views)
        log["cuarms"].append(info)
        if plan is None:
            log["errors"].append(f"{face} row {row}: cuArms {info.get('error')}; fallback one item at a time")
            frames = {}
            for key, o in opts.items():
                s = next(iter(o))
                safe_move(rig, {s: o[s][0]}, rack_est, log)
                frames[key] = []
                for _ in range(FRAMES):
                    rgb, dep = rig.capture(s)
                    frames[key].append((rgb, dep, rig.cam_pose_belief(s)))
                    rig.step(int(FRAME_DT / rig.m.opt.timestep))
                safe_move(rig, {x: np.array(STOW[x]) for x in SIDES}, rack_est, log)
            sk = {s: [k for k, o in opts.items() if next(iter(o)) == s] for s in SIDES}
        else:
            frames = play(rig, plan, sk)
        for s in SIDES:
            view = None
            for key in sk[s]:
                fr = frames.get(key, [])
                kind = dict((k, kd) for k, kd, _, _ in items)[key]
                if not fr:
                    log["items"][key] = {"pred": "unseen", "gt": rig.gt[key], "arm": s}
                    continue
                if kind == "led":
                    st, inf, rois = classify_led(rig, fr, xf(rack_est, rig.layout["leds"][key]["pos"]))
                    u, v, r = rois[-1]
                    rw = rh = r
                else:
                    st, inf, rois = classify_plug(rig, fr, rig.layout["ports"][key], rack_est)
                    u, v, rw, rh = rois[-1] if rois else (0, 0, 0, 0)
                view = fr[-1][0].copy()
                bad = st not in ("ok", "seated")
                cv2.rectangle(view, (u - rw, v - rh), (u + rw, v + rh), (255, 255, 0), 1)
                cv2.putText(view, f"{key.split('.')[-1]}:{st}", (u - 30, v - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 60, 60) if bad else (60, 255, 60), 1, cv2.LINE_AA)
                log["items"][key] = {"pred": st, "gt": rig.gt[key], **inf, "arm": s, "standoff": opts[key][s][1]}
            if view is not None:
                rig.last_view[s] = view
    if rig.obst is not None:
        rig.obst.active = False               # this face's map; the base is not planned with it
    rig.move_spine(DRIVE_SPINE)
    return rack_est


# ----------------------------------------------------------------------------------------- video
class Video:
    W, H = 1280, 720

    def __init__(self, path, rig_model, title):
        import imageio
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.w = imageio.get_writer(path, fps=VIDEO_FPS, codec="libx264", quality=7, macro_block_size=8)
        self.r = mujoco.Renderer(rig_model, 720, 860)
        self.title = title
        self.cam = mujoco.MjvCamera()

    def frame(self, rig):
        d = rig.d
        B = rig.base_true()
        Rk = rig.rack_true()
        look = 0.5 * (B[:3, 3] + Rk[:3, 3]) + [0, 0, 1.0]
        self.cam.lookat[:] = look
        self.cam.distance = 3.6
        self.cam.azimuth = -35 if "front" in rig.phase else 145 if "rear:" in rig.phase else -100
        self.cam.elevation = -22
        self.r.update_scene(d, self.cam, rig.opt)
        main = self.r.render()
        img = np.zeros((self.H, self.W, 3), np.uint8)
        img[:, :860] = main
        for k, s in enumerate(("left", "right")):
            v = cv2.resize(rig.last_view[s], (420, 315))
            img[20 + k * 335:335 + k * 335, 860:1280] = v
            cv2.putText(img, f"{s} wrist cam (assumed D405)", (866, 16 + k * 335), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (230, 230, 230), 1, cv2.LINE_AA)
        lines = [self.title, f"t = {d.time:5.1f} s   {rig.phase}",
                 "injected: " + (", ".join(f"{k} {v}" for k, v in rig.gt.items() if v not in ("ok", "seated")) or "none")]
        for i, t in enumerate(lines):
            cv2.putText(img, t, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self.w.append_data(img)

    def close(self):
        self.w.close()


# ----------------------------------------------------------------------------------------- main
def summarise(logs):
    out = {}
    for lv in LEVELS:
        L = [g for g in logs if g["level"] == lv]
        if not L:
            continue
        S = {k: sum(g["score"].get(k, 0) for g in L)
             for k in ("items", "correct", "tp", "fn", "fp", "type_ok", "unseen", "unseen_defects")}
        loc = [g["localisation"][f] for g in L for f in ("front", "rear") if isinstance(g["localisation"].get(f), dict)]
        out[lv] = {"episodes": len(L), "item_accuracy": round(S["correct"] / S["items"], 3),
                   "defects": S["tp"] + S["fn"] + S["unseen_defects"],
                   "recall": round(S["tp"] / max(1, S["tp"] + S["fn"] + S["unseen_defects"]), 3),
                   "unseen_defects": S["unseen_defects"],
                   "false_alarms": S["fp"], "type_correct": S["type_ok"], "unseen_items": S["unseen"],
                   "episodes_all_correct": sum(g["score"]["correct"] == g["score"]["items"] for g in L),
                   "loc_fail": sum(g["localisation"].get(f) == "failed" for g in L for f in ("front", "rear")),
                   "loc_err_xy_mm_max": max([x["err_xy_mm"] for x in loc], default=None),
                   "loc_err_yaw_deg_max": max([x["err_yaw_deg"] for x in loc], default=None),
                   "arm_rack_contact_episodes": sum(g["stats"]["arm_rack_contact_steps"] > 0 for g in L),
                   "chassis_rack_contact_episodes": sum(g["stats"]["chassis_rack_contact_steps"] > 0 for g in L),
                   "arm_arm_min_dist_m": round(min(g["stats"]["arm_arm_min_dist"] for g in L), 3),
                   "sim_time_s_mean": round(float(np.mean([g["sim_time_s"] for g in L])), 1),
                   **({"arm_obstacle_contact_episodes": sum(g["stats"]["arm_obstacle_contact_steps"] > 0 for g in L),
                       "chassis_obstacle_contact_episodes": sum(g["stats"]["chassis_obstacle_contact_steps"] > 0 for g in L)}
                      if "arm_obstacle_contact_steps" in L[0]["stats"] else {}),
                   "errors": sum(len(g["errors"]) for g in L)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=list(LEVELS), default="easy")
    ap.add_argument("--eval", action="store_true", help="run every level")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", help="mp4 of the first episode of each level ({level} is replaced)")
    ap.add_argument("--out", help="directory for episodes.jsonl and summary.json")
    ap.add_argument("--planner", choices=("baseline", "cuarms"), default="baseline",
                    help="baseline: fixed left/right split + straight line / RRT-Connect; cuarms: sim/inspect/cuarms.py")
    ap.add_argument("--localiser", choices=("aruco", "lightglue"), default="aruco",
                    help="front face: aruco label, or lightglue = no label, match the server fronts (lg_localise.py)")
    ap.add_argument("--clutter", action="store_true",
                    help="add what the rack model does not have: two front door leaves at random angles, a hanging cable")
    ap.add_argument("--depth-map", action="store_true",
                    help="map unmodelled obstacles from the wrist depth and plan around them (needs --planner cuarms)")
    a = ap.parse_args()
    if a.depth_map and a.planner != "cuarms":
        ap.error("--depth-map needs --planner cuarms")
    levels = list(LEVELS) if a.eval else [a.level]
    rig = Rig(seed=a.seed, clutter=a.clutter)
    if a.depth_map:
        from depth_map import DepthMap
        rig.obst = DepthMap(rig)
    if a.planner == "cuarms":
        rig.cu = CuPlanner(rig)
        print(f"cuArms roadmaps: {len(rig.cu.rm['left'].Q)} + {len(rig.cu.rm['right'].Q)} nodes, "
              f"built in {rig.cu.build_s} s on {rig.cu.geo.dev}", flush=True)
    if a.localiser == "lightglue":
        from lg_localise import PanelMatcher
        rig.m.geom_group[rig.m.geom(f"{RACK}_aruco_front").id] = HIDDEN_GROUP      # no label on the front
        rig.lg = PanelMatcher(rig, rig.layout["markers"]["front"])
        print(f"LightGlue: {len(rig.lg.refs)} reference views, "
              f"{[int(r[2].sum()) for r in rig.lg.refs]} panel keypoints, on {rig.lg.dev}", flush=True)
    logs = []
    for lv in levels:
        for e in range(a.episodes):
            seed = a.seed + 1000 * list(LEVELS).index(lv) + e
            rig.video = None
            if a.video and e == 0:
                rig.video = Video(a.video.replace("{level}", lv), rig.m,
                                  f"Mobile FR3 Duo rack inspection | {lv} | seed {seed} | planner: {a.planner}")
            log = run_episode(rig, lv, seed)
            if rig.video is not None:
                rig.video.close()
            logs.append(log)
            s = log["score"]
            print(f"[{lv} {e}] correct {s['correct']}/{s['items']} tp {s['tp']} fn {s['fn']} fp {s['fp']} "
                  f"loc {log['localisation']} contacts {log['stats']['arm_rack_contact_steps']} "
                  f"sim {log['sim_time_s']} s wall {log['wall_time_s']} s {log['errors'] or ''}", flush=True)
            if s["fn"] or s["fp"] or s["correct"] < s["items"]:
                bad = {k: v for k, v in log["items"].items() if v["pred"] != ("amber" if v["gt"] == "blink" else v["gt"])}
                print("   wrong:", bad, flush=True)
    summ = summarise(logs)
    print(json.dumps(summ, indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "episodes.jsonl"), "w") as fh:
            for g in logs:
                fh.write(json.dumps(g) + "\n")
        with open(os.path.join(a.out, "summary.json"), "w") as fh:
            json.dump({"args": vars(a), "summary": summ}, fh, indent=1)


if __name__ == "__main__":
    main()
