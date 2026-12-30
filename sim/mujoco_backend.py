"""MuJoCo stand-in for the Mobile FR3 Duo hardware, used by server.py when TMR_SIM=mujoco.

server.py talks to the real robot through ROS 2 (arms, base) and HTTPS (Spine). In simulation those three
are replaced by the classes here, which keep the same interfaces, so the UI, the IK servo path and the
teleop code run unchanged on a PC without ROS:

  SimArm    same attributes/methods server.Arm uses (q, dq, tau, controllers, mode(), send(), recover() ...)
            send(q, v, t) behaves like a single-point JointTrajectoryController goal: a cubic from the current
            reference to (q, v) in t seconds, tracked by the ui_arm_controller PD gains + gravity compensation
            (the real controller is an effort JTC on top of libfranka, which compensates gravity itself).
  SimSpine  spine.Spine with the REST calls answered in-process (same states, codes and limits).
  base      set_base_twist(vx, vy, wz): body-frame twist like /swerve_drive_controller/cmd_vel, with an
            acceleration limit and a 0.5 s command timeout.
  gripper   set_gripper(side, width): Franka Hand width 0..0.08 m (not wired to the UI yet).

Reflex: a contact force above REFLEX_N on an arm, or a joint torque at its limit, interrupts that arm like a
Franka reflex: the hardware interface leaves 'active', the arm holds where it is, and recover() is needed.

Physics runs in its own thread in real time (1 kHz). The passive viewer (TMR_SIM_VIEWER=1, default) shows
the scene; Ctrl + right-drag on a body pushes it (useful to trigger reflexes or test hand-guiding).
"""
import atexit
import os
import threading
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# TMR_SIM_SCENE=inspect: the server-rack inspection scene (rack, wrist cameras) instead of the table scene
SCENES = {"": "duo_scene.xml", "duo": "duo_scene.xml", "inspect": "inspect_scene.xml"}
SCENE = os.environ.get("TMR_SIM_SCENE", "")
MODEL = os.path.join(HERE, "mjcf", SCENES[SCENE])
JOINTS = [f"fr3v2_joint{i}" for i in range(1, 8)]
SIDES = ("left", "right")
SPINE_JOINT = "franka_spine_vertical_joint"
JTC_SIM = "ui_arm_controller_sim"
GUIDE = "gravity_compensation_example_controller"
HW_NAME = "FrankaHardwareInterface"
# ui_arm_controller gains (config/ui_controllers_extra.yaml)
KP = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])
KD = np.array([30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0])
TAU_MAX = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
REFLEX_N = 80.0          # N, contact force on an arm that trips the simulated reflex
BASE_ACC = (0.5, 0.5, 1.0)   # m/s^2, m/s^2, rad/s^2
BASE_TIMEOUT = 0.5
SPINE_ACC = 0.1          # m/s^2
STATE_DT = 0.02          # how often the arm state seen by server.py is refreshed (50 Hz, like STATE_HZ)


class DuoSim:
    def __init__(self, model_path=MODEL, viewer=None):
        self.m = mujoco.MjModel.from_xml_path(model_path)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        self.inspect_gt = None
        self.model_file = model_path          # what the camera process loads (a copy with the defects, if any)
        if SCENE == "inspect":
            self._setup_inspect()
        mujoco.mj_forward(self.m, self.d)
        self.lock = threading.Lock()
        m = self.m
        self.qa = {s: np.array([m.jnt_qposadr[m.joint(f"{s}_{j}").id] for j in JOINTS]) for s in SIDES}
        self.va = {s: np.array([m.jnt_dofadr[m.joint(f"{s}_{j}").id] for j in JOINTS]) for s in SIDES}
        self.act = {s: np.array([m.actuator(f"{s}_{j}").id for j in JOINTS]) for s in SIDES}
        self.grip_act = {s: m.actuator(f"{s}_gripper").id for s in SIDES}
        self.grip_q = {s: m.jnt_qposadr[m.joint(f"{s}_fr3v2_finger_joint1").id] for s in SIDES}
        self.arm_bodies = {s: {i for i in range(m.nbody) if m.body(i).name.startswith(f"{s}_fr3v2_")
                               and not m.body(i).name.startswith(f"{s}_fr3v2_link0")} for s in SIDES}
        sj = m.joint(SPINE_JOINT)
        self.sp_q, self.sp_v = m.jnt_qposadr[sj.id], m.jnt_dofadr[sj.id]
        self.sp_act = m.actuator("spine").id
        self.base_q = [m.jnt_qposadr[m.joint(n).id] for n in ("base_x", "base_y", "base_yaw")]
        self.base_act = [m.actuator(n).id for n in ("base_x", "base_y", "base_yaw")]
        # per-arm controller state
        self.arm = {}
        for s in SIDES:
            q = self.d.qpos[self.qa[s]].copy()
            self.arm[s] = {"mode": "off", "q_hold": q, "seg": None, "ref_q": q.copy(), "ref_v": np.zeros(7),
                           "fault": "", "tau": np.zeros(7)}
            self.d.ctrl[self.grip_act[s]] = 0.04
        # base: commanded body twist and the ramped twist actually applied
        self.base_cmd, self.base_cmd_t, self.base_v = np.zeros(3), 0.0, np.zeros(3)
        # spine: state machine of the real controller, target and velocity (m, m/s)
        h = float(self.d.qpos[self.sp_q])
        self.spine = {"state": "SwitchedOff", "ref": h, "vref": 0.0, "target": None, "vel": 0.0, "error": 0}
        self.d.ctrl[self.sp_act] = h
        self.t_wall0 = time.time()
        self.steps = 0
        self.rtf = 1.0
        self.viewer = None
        want_viewer = viewer if viewer is not None else os.environ.get("TMR_SIM_VIEWER", "1") == "1"
        if want_viewer:
            try:
                from mujoco import viewer as mj_viewer
                self.viewer = mj_viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
                self.viewer.cam.lookat[:] = [0.5, 0.0, 0.8]
                self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 3.2, -150, -25
                atexit.register(self.viewer.close)      # close the window before interpreter teardown (no segfault)
            except Exception as e:  # noqa: BLE001  (no display, e.g. over ssh)
                print(f"[sim] viewer not started: {type(e).__name__}: {e}", flush=True)
        threading.Thread(target=self._loop, daemon=True, name="mujoco").start()

    def _setup_inspect(self):
        """Rack inspection scene: put the rack a little off its nominal place and inject defects (LED colours,
        cable variants), like sim/inspect/rack_inspect.py's reset. TMR_SIM_INSPECT_SEED picks them; the truth is
        reported in /api/state (mujoco.inspect_gt) for tests only."""
        import tempfile
        from build_server_rack import HIDDEN_GROUP, LED_RGBA, RACK_YAW
        m = self.m
        rng = np.random.default_rng(int(os.environ.get("TMR_SIM_INSPECT_SEED", "0")))
        rack = m.body("srack").id
        dxy, dyaw = rng.uniform(-0.03, 0.03, 2), np.radians(rng.uniform(-2, 2))
        m.body_pos[rack][:2] += dxy
        m.body_quat[rack] = [np.cos((RACK_YAW + dyaw) / 2), 0, 0, np.sin((RACK_YAW + dyaw) / 2)]
        names = [m.geom(i).name for i in range(m.ngeom)]
        leds = {n[len("srack_led_"):]: i for i, n in enumerate(names) if n.startswith("srack_led_")}
        plugs = {}
        for i, n in enumerate(names):
            if n.startswith("srack_plug_"):
                port, var = n[len("srack_plug_"):].rsplit("_", 2)[0:2]
                plugs.setdefault(port, {}).setdefault(var, []).append(i)
        gt = {k: "ok" for k in leds}
        gt.update({k: "seated" for k in plugs})
        items = list(gt)
        rng.shuffle(items)
        for it in items[:3]:
            gt[it] = str(rng.choice(["amber", "off"])) if it in leds else str(rng.choice(["unplugged", "loose"]))
        for k, i in leds.items():
            m.geom_rgba[i] = LED_RGBA[gt[k]]
        for port, var in plugs.items():
            for v, ids in var.items():
                for i in ids:
                    m.geom_group[i] = 0 if v == gt[port] else HIDDEN_GROUP
        self.inspect_gt = {"items": gt, "rack_xy_yaw": [float(m.body_pos[rack][0]), float(m.body_pos[rack][1]),
                                                        float(RACK_YAW + dyaw)]}
        f = os.path.join(tempfile.gettempdir(), f"tmr_inspect_scene_{os.getpid()}.mjb")
        mujoco.mj_saveModel(m, f, None)
        self.model_file = f
        atexit.register(lambda: os.path.exists(f) and os.remove(f))

    # ---------------- physics loop
    def _loop(self):
        dt = self.m.opt.timestep
        t_sim0, t_wall0 = self.d.time, time.time()
        last_view = 0.0
        while True:
            target = time.time() - t_wall0 + t_sim0
            n = 0
            with self.lock:
                while self.d.time < target and n < 50:   # catch up, but never spiral
                    self._control(dt)
                    mujoco.mj_step(self.m, self.d)
                    self._check_reflex()
                    n += 1
                    self.steps += 1
                if n == 50:                               # fell behind: drop the backlog instead of racing
                    t_sim0, t_wall0 = self.d.time, time.time()
            now = time.time()
            if self.viewer is not None and now - last_view > 1 / 60:
                last_view = now
                if self.viewer.is_running():
                    with self.lock:
                        self.viewer.sync()
            time.sleep(0.0005)

    def _control(self, dt):
        d, t = self.d, self.d.time
        for s in SIDES:
            a = self.arm[s]
            qa, va = self.qa[s], self.va[s]
            q, v = d.qpos[qa], d.qvel[va]
            g = d.qfrc_bias[va]
            if a["fault"]:
                tau = KP * (a["q_hold"] - q) - KD * v + g        # brakes engaged: hold where it stopped
            elif a["mode"] == "hold":
                a["ref_q"], a["ref_v"] = self._ref(a, t)
                tau = KP * (a["ref_q"] - q) + KD * (a["ref_v"] - v) + g
            elif a["mode"] == "guide":
                tau = g.copy()                                    # gravity compensation only: push it around
            else:
                tau = KP * (a["q_hold"] - q) - KD * v + g        # 'off': the real arm sits still on its brakes
            tau = np.clip(tau, -TAU_MAX, TAU_MAX)
            a["tau"] = tau
            d.ctrl[self.act[s]] = tau
        # base: ramp toward the commanded body twist, rotate into the world frame
        cmd = self.base_cmd if time.time() - self.base_cmd_t < BASE_TIMEOUT else np.zeros(3)
        dv = np.clip(cmd - self.base_v, -np.array(BASE_ACC) * dt, np.array(BASE_ACC) * dt)
        self.base_v = self.base_v + dv
        yaw = d.qpos[self.base_q[2]]
        c, sn = np.cos(yaw), np.sin(yaw)
        vx, vy, wz = self.base_v
        d.ctrl[self.base_act[0]], d.ctrl[self.base_act[1]], d.ctrl[self.base_act[2]] = c * vx - sn * vy, sn * vx + c * vy, wz
        # spine: trapezoidal profile to the target, gravity feed-forward on the position servo
        sp = self.spine
        if sp["state"] == "SwitchedOn" and sp["target"] is not None:
            err = sp["target"] - sp["ref"]
            vmax = min(sp["vel"], np.sqrt(2 * SPINE_ACC * abs(err)))
            vdes = np.sign(err) * vmax
            sp["vref"] += np.clip(vdes - sp["vref"], -SPINE_ACC * dt, SPINE_ACC * dt)
            sp["ref"] += sp["vref"] * dt
            if abs(err) < 2e-4 and abs(sp["vref"]) < 1e-3:
                sp["ref"], sp["vref"], sp["target"] = sp["target"], 0.0, None
        else:
            sp["vref"] = 0.0
        d.ctrl[self.sp_act] = sp["ref"]
        d.qfrc_applied[self.sp_v] = d.qfrc_bias[self.sp_v]

    @staticmethod
    def _ref(a, t):
        seg = a["seg"]
        if seg is None:
            return a["q_hold"], np.zeros(7)
        t0, T, q0, v0, q1, v1 = seg
        s = t - t0
        if s >= T:
            # past the last point: the JTC holds the final position
            a["q_hold"], a["seg"] = q1, None
            return q1, np.zeros(7)
        # cubic Hermite, like the JTC's spline between the current state and a single goal point
        h = s / T
        h00, h10, h01, h11 = 2 * h**3 - 3 * h**2 + 1, h**3 - 2 * h**2 + h, -2 * h**3 + 3 * h**2, h**3 - h**2
        q = h00 * q0 + h10 * T * v0 + h01 * q1 + h11 * T * v1
        dh00, dh10, dh01, dh11 = 6 * h**2 - 6 * h, 3 * h**2 - 4 * h + 1, -6 * h**2 + 6 * h, 3 * h**2 - 2 * h
        v = (dh00 * q0 + dh10 * T * v0 + dh01 * q1 + dh11 * T * v1) / T
        return q, v

    def _check_reflex(self):
        d, m = self.d, self.m
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for s in SIDES:
                a = self.arm[s]
                if a["fault"] or a["mode"] == "off":
                    continue
                if b1 in self.arm_bodies[s] or b2 in self.arm_bodies[s]:
                    if "finger" in m.body(b1).name or "finger" in m.body(b2).name:
                        continue                     # grasping is allowed to squeeze
                    mujoco.mj_contactForce(m, d, i, f6)
                    if abs(f6[0]) > REFLEX_N:
                        other = m.body(b2 if b1 in self.arm_bodies[s] else b1).name
                        self._trip(s, f"碰撞反射（{other}，{abs(f6[0]):.0f} N）")
        for s in SIDES:
            a = self.arm[s]
            if not a["fault"] and a["mode"] == "hold" and np.any(np.abs(a["tau"]) >= TAU_MAX - 1e-6):
                self._trip(s, "力矩到達上限")

    def _trip(self, s, why):
        a = self.arm[s]
        a["fault"] = why
        a["q_hold"] = self.d.qpos[self.qa[s]].copy()
        a["seg"] = None
        print(f"[sim] {s} arm reflex: {why}", flush=True)

    # ---------------- API used by SimArm / SimSpine / server.py
    def arm_state(self, s):
        with self.lock:
            return (self.d.qpos[self.qa[s]].tolist(), self.d.qvel[self.va[s]].tolist(),
                    self.arm[s]["tau"].tolist())

    def arm_set_mode(self, s, mode):
        with self.lock:
            a = self.arm[s]
            a["mode"] = mode
            a["q_hold"] = self.d.qpos[self.qa[s]].copy()
            a["seg"] = None

    def arm_send(self, s, q, v, t):
        with self.lock:
            a = self.arm[s]
            if a["mode"] != "hold" or a["fault"]:
                return
            rq, rv = self._ref(a, self.d.time)
            a["seg"] = (self.d.time, max(float(t), 1e-3), rq.copy(), rv.copy(), np.array(q, float), np.array(v, float))

    def arm_fault(self, s):
        return self.arm[s]["fault"]

    def arm_recover(self, s):
        with self.lock:
            a = self.arm[s]
            a["fault"] = ""
            a["mode"] = "off"
            a["q_hold"] = self.d.qpos[self.qa[s]].copy()
            a["seg"] = None

    def set_base_twist(self, vx, vy, wz):
        self.base_cmd = np.array([vx, vy, wz], float)
        self.base_cmd_t = time.time()

    def base_pose(self):
        with self.lock:
            return [float(self.d.qpos[i]) for i in self.base_q]

    def set_gripper(self, s, width):
        with self.lock:
            self.d.ctrl[self.grip_act[s]] = float(np.clip(width / 2.0, 0.0, 0.04))

    def gripper_width(self, s):
        with self.lock:
            return 2.0 * float(self.d.qpos[self.grip_q[s]])

    def spine_height(self):
        with self.lock:
            return float(self.d.qpos[self.sp_q])

    def info(self):
        """Simulator status for /api/state: base pose in the world (x, y, yaw), real-time factor, grippers."""
        now = time.time()
        if not hasattr(self, "_rtf_mark"):
            self._rtf_mark = (now, self.d.time)
        t0, s0 = self._rtf_mark
        if now - t0 > 1.0:
            self.rtf = (self.d.time - s0) / (now - t0)
            self._rtf_mark = (now, self.d.time)
        return {"base": [round(x, 4) for x in self.base_pose()], "rtf": round(self.rtf, 2),
                "scene": SCENE or "duo", "inspect_gt": self.inspect_gt,
                "gripper": {s: round(self.gripper_width(s), 4) for s in SIDES},
                "viewer": self.viewer is not None and self.viewer.is_running()}

    def reset(self):
        """Back to the home keyframe (arms, spine, base, cube)."""
        with self.lock:
            mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
            mujoco.mj_forward(self.m, self.d)
            for s in SIDES:
                a = self.arm[s]
                a.update(q_hold=self.d.qpos[self.qa[s]].copy(), seg=None, fault="")
                self.d.ctrl[self.grip_act[s]] = 0.04
            h = float(self.d.qpos[self.sp_q])
            self.spine.update(state="SwitchedOff", ref=h, vref=0.0, target=None, error=0)
            self.base_cmd, self.base_v = np.zeros(3), np.zeros(3)


class SimArm:
    """Drop-in for server.Arm on top of DuoSim (same fields and methods that server.py uses)."""

    def __init__(self, sim, name):
        self.sim = sim
        self.name = name
        self.q = self.dq = self.tau = None
        self.stamp = 0.0
        self.controllers = {JTC_SIM: "inactive", GUIDE: "inactive"}
        self.ctrl_stamp = time.time()
        self.f_ext = None
        self.rate = None
        self.robot_mode = None
        self.rs_stamp = 0.0
        self.f_stamp = 0.0
        self.hw = {HW_NAME: "active"}
        self.fault = ""
        self.stall_t0 = None
        self.stall_q = None
        self.ik = None
        self.note = ""
        self.q_cmd = None
        self.motion = None
        self.last_beat = 0.0
        threading.Thread(target=self._state_loop, daemon=True).start()

    def _state_loop(self):
        while True:
            self.q, self.dq, self.tau = self.sim.arm_state(self.name)
            self.stamp = time.time()
            time.sleep(STATE_DT)

    def connected(self):
        return self.q is not None and time.time() - self.stamp < 1.0

    def jtc(self):
        return JTC_SIM

    def mode(self):
        if self.controllers.get(JTC_SIM) == "active":
            return "hold"
        if self.controllers.get(GUIDE) == "active":
            return "guide"
        return "off"

    def refresh_controllers(self):
        self.ctrl_stamp = time.time()

    def refresh_hw(self):
        why = self.sim.arm_fault(self.name)
        if why:
            self.hw = {HW_NAME: "inactive"}
            self.fault = "硬體介面狀態 inactive（控制已中斷）：" + why
        else:
            self.hw = {HW_NAME: "active"}
            if self.fault.startswith("硬體介面狀態"):
                self.fault = ""

    def recover(self):
        self.sim.arm_recover(self.name)
        self.controllers = {JTC_SIM: "inactive", GUIDE: "inactive"}
        self.refresh_hw()
        self.fault = ""
        return True, "已恢復（模擬）。請重新切到「保持」"

    def switch(self, activate, deactivate):
        if self.sim.arm_fault(self.name) and activate:
            return False, "手臂在反射狀態，先按「恢復」"
        for c in deactivate:
            if c in self.controllers:
                self.controllers[c] = "inactive"
        for c in activate:
            if c in self.controllers:
                self.controllers[c] = "active"
        self.sim.arm_set_mode(self.name, self.mode())
        return True, "ok"

    def send(self, q, v, t):
        self.sim.arm_send(self.name, q, v, t)


def make_sim_spine(Spine, sim):
    """spine.Spine whose REST calls are answered by the simulator (same endpoints, states and codes)."""

    class SimSpine(Spine):
        def __init__(self):
            self.sim = sim
            super().__init__("sim://spine", poll_s=0.2)

        def _req(self, method, path, body=None):
            sp = self.sim.spine
            if method == "GET":
                if path == "/state":
                    return 200, {"state": sp["state"]}
                if path == "/position-mm":
                    return 200, {"position": round(self.sim.spine_height() * 1000.0, 1)}
                if path == "/error":
                    return 200, {"error_code": sp["error"], "description": ""}
                if path == "/parameters":
                    return 200, {"user_limits": {"lower_limit_in_mm": 0, "upper_limit_in_mm": 770}}
                return 404, "not found"
            with self.sim.lock:
                if path == "/spine:switch-on":
                    if sp["state"] == "Fault":
                        return 424, "fault"
                    sp["state"] = "SwitchedOn"
                    return 200, None
                if path == "/spine:switch-off":
                    sp.update(state="SwitchedOff", target=None)
                    return 200, None
                if path == "/spine:fault-reset":
                    sp.update(state="SwitchedOff", error=0)
                    return 200, None
                if path == "/motion:quick-stop":
                    sp.update(state="SwitchedOff", target=None)
                    return 200, None
                if path == "/motion-mm:start":
                    if sp["state"] != "SwitchedOn" or sp["target"] is not None:
                        return 424, "not switched on or moving"
                    try:
                        mm, vel = float(body["position"]), float(body["velocity"])
                    except (KeyError, TypeError, ValueError):
                        return 422, "bad body"
                    if not 0 <= mm <= 770:
                        return 422, "out of range"
                    sp.update(target=mm / 1000.0, vel=vel / 1000.0)
                    return 200, None
            return 404, "not found"

    return SimSpine()
