#!/usr/bin/env python3
"""TMR control UI server (Mobile FR3 Duo).

Web page on http://<jetson>:8080. Talks ROS 2 to:
  /<arm>/ui_arm_controller[_sim]   JointTrajectoryController (from run_arm.sh)
  /<arm>/joint_states
  /<arm>/controller_manager        switch between hold (JTC) and hand-guide (gravity comp)
  /swerve_drive_controller/cmd_vel base (from gamepad_demo / mobile_teleop)

Every motion is hold-to-run: the browser re-sends the command every 100 ms while a
button is held; if nothing arrives for DEADMAN_S the server stops the motion.
This is a convenience stop, NOT a safety function: use the E-stops.
"""
import base64
import hashlib
import json
import math
import os
import re
import socket
import ssl
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# TMR_SIM=mujoco: no ROS. Arms, base and Spine are simulated in MuJoCo (sim/mujoco_backend.py) behind the same
# interfaces, so everything above the hardware layer (UI, IK servo, teleop) runs unchanged on a PC.
SIM = os.environ.get("TMR_SIM", "") == "mujoco"
if not SIM:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from builtin_interfaces.msg import Duration
    from controller_manager_msgs.srv import ListControllers, SwitchController, ListHardwareComponents, SetHardwareComponentState
    from franka_msgs.action import ErrorRecovery
    from lifecycle_msgs.msg import State as LifecycleState
    from rclpy.action import ActionClient
    from geometry_msgs.msg import TwistStamped, WrenchStamped
    from franka_msgs.msg import FrankaRobotState
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TMR_UI_PORT", "8080"))
ARMS = {"right": "172.16.16.11", "left": "172.16.16.12"}
BASE_IP = "172.16.16.10"
JOINTS = [f"fr3v2_joint{i}" for i in range(1, 8)]
# fr3v2/joint_limits.yaml
LIMITS = [(-2.90074, 2.90074), (-1.83609, 1.83609), (-2.90074, 2.90074), (-3.07702, -0.11694),
          (-2.87630, 2.87630), (0.43982, 4.62163), (-3.05083, 3.05083)]
MARGIN = 0.10            # rad kept away from every joint limit
JOG_MAX = 0.30           # rad/s, upper bound for the speed slider
GOTO_MAX = 0.30          # rad/s, fastest joint when moving to a saved pose
MAX_LEAD = 0.05          # rad, command may lead the measured position by at most this
STOP_DIST = 0.03         # rad, longest braking distance after a stop
BASE_LIN_MAX = 0.20      # m/s
BASE_ANG_MAX = 0.40      # rad/s
DEADMAN_S = 0.25
# Planned joint trajectories (/api/traj, used by the rack inspection in control/inspect/): the planner sends the
# whole timed path of one or both arms; it is played here under the same limits as every other motion, and only
# while the sender keeps calling /api/traj/beat.
TRAJ_MAX = float(os.environ.get("TMR_TRAJ_MAX", "0.5" if os.environ.get("TMR_SIM", "") == "mujoco" else "0.30"))   # rad/s (0.8 in the simulation trips its torque-limit reflex on joint 5)
TRAJ_TIMEOUT = 0.5       # s without a beat -> the arms brake
TRAJ_START_TOL = 0.05    # rad, the first point must be where the arm is
ODOM_TOPIC = os.environ.get("TMR_ODOM_TOPIC", "/swerve_drive_controller/odom")   # nav_msgs/Odometry (name not verified on the robot)
# Extra 1 kHz subscriptions (external force, on-time rate). Every subscriber makes the real-time
# control loop serialise and send that topic each millisecond, so they are OFF unless TMR_UI_DIAG=1.
DIAG = os.environ.get("TMR_UI_DIAG") == "1"
STATE_HZ = 50.0          # how often the 1 kHz measured joint state is sampled
STATE_QOS = None if SIM else QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
TICK_S = 0.04            # 25 Hz arm command stream
if SIM:
    TICK_S = 0.004       # MuJoCo simulation only: 250 Hz (the real arms stay at 25 Hz)
POSES_FILE = os.environ.get("TMR_UI_POSES") or os.path.join(HERE, "poses.json")

from spine import Spine  # noqa: E402  (stdlib-only client for the Spine API on the TMR base)
if SIM:
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "sim"))
    from mujoco_backend import DuoSim, SimArm, make_sim_spine  # noqa: E402
    SIMULATOR = DuoSim()
    SPINE = make_sim_spine(Spine, SIMULATOR)
    from sim_camera import start_process as start_sim_cameras  # noqa: E402  (camera.py's API on port 8081)
    SIM_CAMERAS = start_sim_cameras(SIMULATOR, int(os.environ.get("TMR_CAM_PORT", "8081")))
else:
    SIMULATOR = None
    SPINE = Spine(f"https://{BASE_IP}/spine/api")

# Cartesian control (differential IK with Pinocchio). Optional: without it the joint-space UI still works.
CART_LIN_MAX = 0.10      # m/s, flange speed limit for Cartesian jog / servo
CART_ANG_MAX = 0.50      # rad/s
ARM_GAP_MIN = 0.22       # m between the two arms' centre lines; Cartesian motion may not close below this
IK = None
IK_ERR = ""
# TMR_IK picks the solver (ik/bench_ik.py compares them): dls = DuoIK, damped least squares (default);
# pink = PinkIK, a QP (needs pin-pink); dls-opt = DlsOptIK, box-constrained damped least squares (no extra library).
# The -null / -posture variants and dls-opt also pull the joints toward where they were when the motion started
# (the redundant DOF, i.e. the elbow), so it does not drift or stay stuck when stretched out.
IK_KIND = os.environ.get("TMR_IK", "dls")
IK_POSTURE = IK_KIND in ("dls-null", "pink-posture", "dls-opt")
try:
    import sys
    sys.path.insert(0, os.path.join(HERE, "ik"))
    import numpy as np
    import pinocchio as pin
    if IK_KIND in ("dls", "dls-null"):
        from duo_ik import DuoIK
        IK = DuoIK(os.path.join(HERE, "ik", "duo.urdf"), margin=0.10)
    elif IK_KIND in ("pink", "pink-posture"):
        from pink_ik import PinkIK
        IK = PinkIK(os.path.join(HERE, "ik", "duo.urdf"), margin=0.10)
    elif IK_KIND == "dls-opt":
        from dls_opt_ik import DlsOptIK
        IK = DlsOptIK(os.path.join(HERE, "ik", "duo.urdf"), margin=0.10)
    else:
        raise ValueError(f"TMR_IK={IK_KIND!r}: use dls, dls-null, pink, pink-posture or dls-opt")
except Exception as e:  # noqa: BLE001
    IK_ERR = f"{type(e).__name__}: {e}"
# 3D scene (robot bodies + external-load estimate) for the web view. Optional as well.
SCENE = None
SCENE_ERR = ""
try:
    from scene import Scene
    if os.environ.get("FRANKA_DESCRIPTION"):     # a clone of github.com/frankarobotics/franka_description
        _desc = os.environ["FRANKA_DESCRIPTION"]
    else:
        from ament_index_python.packages import get_package_share_directory
        _desc = get_package_share_directory("franka_description")
    SCENE = Scene(os.path.join(HERE, "ik", "duo.urdf"), [os.path.dirname(os.path.abspath(_desc))])
except Exception as e:  # noqa: BLE001
    SCENE_ERR = f"{type(e).__name__}: {e}"
# Quest 3 teleoperation (teleop.py): WebXR page /quest, input over the WebSocket /ws/teleop. WebXR needs HTTPS on the
# headset, so the same handler is also served over TLS on HTTPS_PORT with a self-signed certificate (certs/).
import teleop  # noqa: E402
HTTPS_PORT = int(os.environ.get("TMR_UI_HTTPS_PORT", "8443"))
CAM_PORT = int(os.environ.get("TMR_CAM_PORT", "8081"))
CERT_DIR = os.path.join(HERE, "certs")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
VENDOR_RE = re.compile(r"^/vendor/([\w.\-]+\.js)$")
MESH_RE = re.compile(r"^/mesh/(\d+)\.stl$")
CONTROLLERS = ("ui_arm_controller", "ui_arm_controller_sim")
GUIDE = "gravity_compensation_example_controller"


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sec_to_duration(s):
    d = Duration()
    d.sec = int(s)
    d.nanosec = int((s - int(s)) * 1e9)
    return d


class Arm:
    def __init__(self, node, name, state_node):
        self.node = node
        self.name = name
        self.q = None
        self.dq = None
        self.tau = None                # measured joint torques (Nm), for the load estimate in the 3D view
        self.stamp = 0.0
        self.controllers = {}          # name -> state
        self.ctrl_stamp = 0.0
        self.pubs = {c: node.create_publisher(JointTrajectory, f"/{name}/{c}/joint_trajectory", 10)
                     for c in CONTROLLERS}
        # Real robot: measured_joint_states comes straight from libfranka.
        # /<arm>/joint_states is merged by joint_state_publisher, which fills joints it has
        # not heard from with placeholder values (mid-range), so it is used ONLY in simulation.
        self.meas = None
        # The topic is 1 kHz. It lives on its own node that is polled at STATE_HZ with a
        # keep-last-1 queue, so Python handles ~50 messages/s per arm instead of 1000
        # (handling all of them cost a full CPU core next to the real-time control loop).
        state_node.create_subscription(JointState, f"/{name}/franka_robot_state_broadcaster/measured_joint_states",
                                       self._on_meas, STATE_QOS)  # published BEST_EFFORT
        # Franka's own estimate of the external force on the end effector, in the ARM base frame (read-only).
        self.f_ext = None
        self.rate = None; self.robot_mode = None; self.rs_stamp = 0.0
        if DIAG:
            state_node.create_subscription(FrankaRobotState, f"/{name}/franka_robot_state_broadcaster/robot_state",
                                           self._on_rs, STATE_QOS)
        self.f_stamp = 0.0
        if DIAG:
            state_node.create_subscription(WrenchStamped, f"/{name}/franka_robot_state_broadcaster/external_wrench_in_base_frame",
                                           self._on_wrench, STATE_QOS)
        self.sim_js = None
        node.create_subscription(JointState, f"/{name}/joint_states", self._on_sim_js, 10)
        self.list_cli = node.create_client(ListControllers, f"/{name}/controller_manager/list_controllers")
        self.switch_cli = node.create_client(SwitchController, f"/{name}/controller_manager/switch_controller")
        # Recovery after a reflex: clear the robot error, bring the hardware component back to active.
        self.hw_cli = node.create_client(ListHardwareComponents, f"/{name}/controller_manager/list_hardware_components")
        self.hwset_cli = node.create_client(SetHardwareComponentState, f"/{name}/controller_manager/set_hardware_component_state")
        self.rec_cli = ActionClient(node, ErrorRecovery, f"/{name}/action_server/error_recovery")
        self.hw = {}                   # hardware component name -> lifecycle state label
        self.fault = ""                # non-empty: control is believed to be interrupted, and why
        self.stall_t0 = None           # stall detector: when the current commanded motion started ...
        self.stall_q = None            # ... and where the arm was then
        # motion state (guarded by Ui.lock)
        self.ik = None                 # last differential-IK diagnostics
        self.note = ""                 # why the last Cartesian motion was refused/stopped
        self.q_cmd = None
        self.motion = None             # {"kind": "jog", "joint", "dir", "speed"} | {"kind": "goto", "target"}
        self.last_beat = 0.0

    @staticmethod
    def _parse(msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(j in idx for j in JOINTS):
            return None
        q = [msg.position[idx[j]] for j in JOINTS]
        dq = [msg.velocity[idx[j]] if len(msg.velocity) == len(msg.name) else 0.0 for j in JOINTS]
        return q, dq, time.time()

    @staticmethod
    def _effort(msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if len(msg.effort) != len(msg.name) or not all(j in idx for j in JOINTS):
            return None
        return [msg.effort[idx[j]] for j in JOINTS]

    def _on_rs(self, msg):
        self.rate = float(msg.control_command_success_rate)
        self.robot_mode = int(msg.robot_mode)
        self.rs_stamp = time.time()

    def _on_wrench(self, msg):
        f = msg.wrench.force
        self.f_ext = [f.x, f.y, f.z]
        self.f_stamp = time.time()

    def _on_meas(self, msg):
        r = self._parse(msg)
        if r:
            self.meas = r
            self.q, self.dq, self.stamp = r
            self.tau = self._effort(msg)

    def _on_sim_js(self, msg):
        r = self._parse(msg)
        if r:
            self.sim_js = r
            if self.jtc() == "ui_arm_controller_sim":
                self.q, self.dq, self.stamp = r

    def connected(self):
        return self.q is not None and time.time() - self.stamp < 1.0

    def jtc(self):
        """Name of the loaded trajectory controller, if any."""
        for c in CONTROLLERS:
            if c in self.controllers:
                return c
        return None

    def mode(self):
        c = self.jtc()
        if c and self.controllers.get(c) == "active":
            return "hold"
        if self.controllers.get(GUIDE) == "active":
            return "guide"
        return "off"

    def refresh_controllers(self):
        if not self.list_cli.service_is_ready():
            self.controllers = {}
            return
        fut = self.list_cli.call_async(ListControllers.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 1.0:
            time.sleep(0.01)
        if fut.done() and fut.result() is not None:
            self.controllers = {c.name: c.state for c in fut.result().controller}
            self.ctrl_stamp = time.time()

    @staticmethod
    def _wait(fut, timeout):
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            time.sleep(0.01)
        return fut.result() if fut.done() else None

    def refresh_hw(self):
        if not self.hw_cli.service_is_ready():
            self.hw = {}
            return
        r = self._wait(self.hw_cli.call_async(ListHardwareComponents.Request()), 1.0)
        if r is not None:
            self.hw = {c.name: c.state.label for c in r.component}
            bad = {n: st for n, st in self.hw.items() if st != "active"}
            if bad:
                self.fault = "硬體介面狀態 " + "、".join(f"{st}" for st in bad.values()) + "（控制已中斷）"
            elif self.fault.startswith("硬體介面狀態"):
                self.fault = ""

    def recover(self):
        """Clear a reflex and get back to a state where 「保持」 can be switched on again. Never moves the arm
        and never re-activates a controller: the operator does that deliberately afterwards."""
        log = []
        # 1. robot-side error recovery (Franka's ErrorRecovery action -> libfranka automaticErrorRecovery)
        if self.rec_cli.server_is_ready():
            gh = self._wait(self.rec_cli.send_goal_async(ErrorRecovery.Goal()), 5.0)
            if gh is None or not gh.accepted:
                log.append("清除手臂錯誤：沒有被接受")
            else:
                res = self._wait(gh.get_result_async(), 10.0)
                log.append("清除手臂錯誤：" + ("成功" if res is not None and res.status == 4 else "失敗"))
        else:
            log.append("清除手臂錯誤：略過（找不到 error_recovery）")
        # 2. hardware component back to active (it is taken out of 'active' when read()/write() reports an error)
        self.refresh_hw()
        ok = True
        for name, st in list(self.hw.items()):
            if st == "active":
                continue
            if not self.hwset_cli.service_is_ready():
                ok = False
                log.append("硬體介面：服務未連線")
                break
            for target, label in ((LifecycleState.PRIMARY_STATE_INACTIVE, "inactive"), (LifecycleState.PRIMARY_STATE_ACTIVE, "active")):
                if label == "inactive" and st != "unconfigured":
                    continue
                req = SetHardwareComponentState.Request()
                req.name = name
                req.target_state.id = target
                req.target_state.label = label
                r = self._wait(self.hwset_cli.call_async(req), 5.0)
                if r is None or not r.ok:
                    ok = False
                    log.append(f"硬體介面 → {label}：失敗")
                    break
            else:
                log.append("硬體介面：已重新啟用")
        # 3. controllers off, so the next 「保持」 starts torque control cleanly
        self.refresh_controllers()
        sw_ok, _ = self.switch([], [GUIDE] + [c for c in CONTROLLERS if c in self.controllers])
        if not sw_ok:
            ok = False
            log.append("關閉控制器：失敗（需要重啟手臂程式）")
        self.refresh_hw()
        if ok and all(st == "active" for st in self.hw.values()):
            self.fault = ""
            return True, "已恢復（" + "；".join(log) + "）。請重新切到「保持」"
        return False, "恢復未完成：" + "；".join(log)

    def switch(self, activate, deactivate):
        if not self.switch_cli.service_is_ready():
            return False, "controller_manager 未連線"
        req = SwitchController.Request()
        req.activate_controllers = [c for c in activate if c in self.controllers and self.controllers[c] != "active"]
        req.deactivate_controllers = [c for c in deactivate if self.controllers.get(c) == "active"]
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout = sec_to_duration(2.0)
        if not req.activate_controllers and not req.deactivate_controllers:
            return True, "no change"
        fut = self.switch_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 3.0:
            time.sleep(0.01)
        ok = fut.done() and fut.result() is not None and fut.result().ok
        self.refresh_controllers()
        return ok, "ok" if ok else "switch_controller 失敗（看 run_arm 的終端）"

    def send(self, q, v, t):
        c = self.jtc()
        if not c:
            return
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q]
        p.velocities = [float(x) for x in v]
        p.time_from_start = sec_to_duration(t)
        msg.points = [p]
        self.pubs[c].publish(msg)


class Ui:
    def _state_loop(self):
        ex = SingleThreadedExecutor()
        ex.add_node(self.state_node)
        while rclpy.ok():
            t0 = time.time()
            for _ in range(3 * len(ARMS)):
                ex.spin_once(timeout_sec=0.0)
            time.sleep(max(0.0, 1.0 / STATE_HZ - (time.time() - t0)))

    def __init__(self):
        self.lock = threading.Lock()
        if SIM:
            self.arms = {n: SimArm(SIMULATOR, n) for n in ARMS}
        else:
            rclpy.init()
            self.node = Node("tmr_ui")
            self.state_node = Node("tmr_ui_state")
            self.arms = {n: Arm(self.node, n, self.state_node) for n in ARMS}
            self.base_pub = self.node.create_publisher(TwistStamped, "/swerve_drive_controller/cmd_vel", 10)
            try:
                from nav_msgs.msg import Odometry
                self.node.create_subscription(Odometry, ODOM_TOPIC, self._on_odom, 10)
            except Exception as e:  # noqa: BLE001  (the UI works without odometry; the inspection will refuse to drive)
                print(f"odometry not subscribed: {type(e).__name__}: {e}", flush=True)
        self.odom, self.odom_stamp = None, 0.0
        self.base_cmd = None           # (vx, vy, wz)
        self.base_beat = 0.0
        self.base_deadman, self.base_src = DEADMAN_S, "ui"
        self.teleop = None             # the active teleop.TeleopSession (one headset at a time)
        self.base_was_moving = False
        self.desk = {"fci": {}, "wheels": {}, "stamp": 0.0}
        self.poses = self._load_poses()
        if not SIM:
            self.executor = MultiThreadedExecutor()
            self.executor.add_node(self.node)
            threading.Thread(target=self.executor.spin, daemon=True).start()
            threading.Thread(target=self._state_loop, daemon=True).start()
        threading.Thread(target=self._arm_loop, daemon=True).start()
        threading.Thread(target=self._base_loop, daemon=True).start()
        threading.Thread(target=self._slow_loop, daemon=True).start()

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.odom, self.odom_stamp = [float(p.x), float(p.y), yaw], time.time()

    def odometry(self):
        """Base pose from odometry (x, y m, yaw rad, in the odometry frame) and its age; None if there is none."""
        if SIM:
            return {"pose": SIMULATOR.base_pose(), "age": 0.0, "source": "mujoco"}
        if self.odom is None:
            return {"pose": None, "age": None, "source": ODOM_TOPIC}
        return {"pose": self.odom, "age": round(time.time() - self.odom_stamp, 3), "source": ODOM_TOPIC}

    # ---------- persistence
    def _load_poses(self):
        try:
            with open(POSES_FILE) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"left": {}, "right": {}}

    def _save_poses(self):
        tmp = POSES_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.poses, f, indent=1)
        os.replace(tmp, POSES_FILE)

    # ---------- loops
    def _slow_loop(self):
        ctx = ssl._create_unverified_context()

        def get(url):
            try:
                with urllib.request.urlopen(url, timeout=2, context=ctx) as r:
                    return json.loads(r.read().decode())
            except Exception:
                return None

        while True:
            for a in self.arms.values():
                a.refresh_controllers()
                a.refresh_hw()
            if SIM:
                self.desk = {"fci": {n: "sim" for n in ARMS}, "wheels": {0: "sim", 1: "sim"}, "stamp": time.time()}
                time.sleep(0.2)
                continue
            fci = {}
            for n, ip in ARMS.items():
                r = get(f"https://{ip}/api/fci")
                fci[n] = r.get("status") if isinstance(r, dict) else "?"
            wheels = {}
            for w in (0, 1):
                r = get(f"https://{BASE_IP}/drive/api/wheel/{w}/state")
                wheels[w] = r if isinstance(r, str) else "?"
            self.desk = {"fci": fci, "wheels": wheels, "stamp": time.time()}
            time.sleep(1.0)

    def _arm_loop(self):
        while True:
            t0 = time.time()
            with self.lock:
                for a in self.arms.values():
                    self._step_arm(a)
            time.sleep(max(0.0, TICK_S - (time.time() - t0)))

    @staticmethod
    def _sync_spine():
        """The arms ride on the Spine: give the kinematic model its measured height (m)."""
        sp = SPINE.snapshot()
        h = sp["pos"] / 1000.0 if sp.get("ok") and sp.get("pos") is not None else None
        if IK is not None and h is not None:
            IK.set_spine(h)
        return h

    # --- Rho shadow mode: the model's predictions are stored and drawn, never executed -------------
    rho = {"task": "", "pred": None, "stamp": 0.0, "ms": None, "state": None}

    def rho_obs(self):
        if SCENE is None:
            return {"ok": False, "msg": SCENE_ERR}
        h = self._sync_spine()
        qs = {n: (a.q if a.connected() else None) for n, a in self.arms.items()}
        with self.lock:
            st = SCENE.rho_state(qs, h)
        return {"ok": st is not None, "msg": "" if st is not None else "手臂未連線", "state": st, "task": self.rho["task"]}

    def rho_pred(self, d):
        if SCENE is None:
            return False, SCENE_ERR
        acts = d.get("actions")
        if not isinstance(acts, list) or not acts or any(not isinstance(r, list) or len(r) != 16 for r in acts) or len(acts) > 200:
            return False, "bad actions"
        self.rho.update(pred=acts, stamp=time.time(), ms=d.get("ms"), state=d.get("state"))
        return True, "ok"

    def rho_view(self, qs, h):
        r = self.rho
        out = {"task": r["task"], "age": round(time.time() - r["stamp"], 1) if r["pred"] else None, "ms": r["ms"], "paths": None}
        if r["pred"] and time.time() - r["stamp"] < 10 and all(q is not None for q in qs.values()):
            out["paths"] = SCENE.rho_to_base(r["pred"], qs, h)
        return out

    def scene(self):
        if SCENE is None:
            return {"ok": False, "msg": SCENE_ERR}
        h = self._sync_spine()
        live = {n: a.connected() for n, a in self.arms.items()}
        sim = any(a.jtc() == "ui_arm_controller_sim" for a in self.arms.values())
        with self.lock:
            r = SCENE.update({n: (a.q if live[n] else None) for n, a in self.arms.items()},
                             {n: (a.tau if live[n] and not sim else None) for n, a in self.arms.items()}, h)
            r["rho"] = self.rho_view({n: (a.q if live[n] else None) for n, a in self.arms.items()}, h)
        r.update(ok=True, spine=h, live=live)
        return r

    def _step_arm(self, a):
        if a.motion is None:
            a.stall_t0 = None
            return
        if not a.connected() or a.mode() != "hold":
            a.motion = None
            return
        if time.time() - a.last_beat > a.motion.get("timeout", DEADMAN_S):
            self._stop_arm(a)
            if a.motion is None and self.teleop is not None:
                a.note = "遙操訊號中斷，手臂已停止"
            return
        q_meas = a.q
        dq_cmd = [0.0] * 7
        if a.motion["kind"] == "jog":
            j = a.motion["joint"]
            dq_cmd[j] = a.motion["dir"] * a.motion["speed"]
        elif a.motion["kind"] in ("cart", "servo", "teleop"):
            other = next(o for o in self.arms.values() if o is not a)
            if other.q is None:
                self._stop_arm(a)
                a.note = "另一支手臂沒有關節資料，無法檢查兩臂距離"
                return
            qc = np.array(a.q_cmd)
            q_rest = a.motion.get("q_rest") if IK_POSTURE else None
            if a.motion["kind"] == "cart":
                qd, info = IK.twist_step(a.name, qc, a.motion["twist"], TICK_S, dq_max=JOG_MAX, q_rest=q_rest)
            else:
                qd, info = IK.pose_step(a.name, qc, a.motion["pose"], TICK_S, q_rest=q_rest, v_max=a.motion["lin"],
                                        w_max=a.motion["ang"], dq_max=JOG_MAX, kp=a.motion.get("kp", 4.0),
                                        v_ff=a.motion.get("v_ff"), w_ff=a.motion.get("w_ff"))
            pair = (lambda q: (q, other.q)) if a.name == "left" else (lambda q: (other.q, q))
            g0, g1 = IK.arm_gap(*pair(qc)), IK.arm_gap(*pair(qd))
            a.ik = {"manip": round(info["manip"], 4), "gap": round(g1, 3), "frozen": info["frozen"],
                    "scale": round(info["scale"], 2), "pos_err": round(info.get("pos_err", 0.0), 4)}
            if g1 < ARM_GAP_MIN and g1 < g0 - 1e-6:
                self._stop_arm(a)
                a.note = f"兩臂距離 {g1:.2f} m 已到下限 {ARM_GAP_MIN:.2f} m，這個方向不能再走"
                return
            dq_cmd = [float(x) for x in (qd - qc) / TICK_S]
        elif a.motion["kind"] == "traj":   # planned path: follow it in time, piecewise linear between its points
            Q, dt = a.motion["Q"], a.motion["dt"]
            # wait for the arms: while any arm on the path trails its command, the path's clock stands still for
            # all of them (their timing against each other is part of the plan), instead of the command running
            # ahead into the MAX_LEAD clamp
            for o in self.arms.values():
                if o.motion is not None and o.motion.get("kind") == "traj" and o.q is not None and \
                        max(abs(c - m) for c, m in zip(o.q_cmd, o.q)) > 0.5 * MAX_LEAD:
                    a.motion["t0"] += TICK_S
                    break
            x = (time.time() - a.motion["t0"]) / dt
            if x >= len(Q) - 1:
                tgt = Q[-1]
                if max(abs(t - c) for t, c in zip(tgt, a.q_cmd)) < 1e-3:
                    a.send(tgt, [0.0] * 7, 0.2)
                    a.q_cmd = list(tgt)
                    a.motion = None
                    a.traj_state = "done"
                    return
            else:
                k = int(x)
                u = x - k
                tgt = [Q[k][i] + (Q[k + 1][i] - Q[k][i]) * u for i in range(7)]
            a.traj_k = min(int(x), len(Q) - 1)
            dq_cmd = [clamp((t - c) / TICK_S, -1.5 * TRAJ_MAX, 1.5 * TRAJ_MAX) for t, c in zip(tgt, a.q_cmd)]
        else:  # goto: straight line in joint space, fastest joint at GOTO_MAX
            err = [t - c for t, c in zip(a.motion["target"], a.q_cmd)]
            m = max(abs(e) for e in err)
            if m < 1e-3:
                a.send(a.q_cmd, [0.0] * 7, 0.2)
                a.motion = None
                return
            scale = min(a.motion.get("speed") or GOTO_MAX, GOTO_MAX, m / TICK_S) / m
            dq_cmd = [e * scale for e in err]
        q_new = []
        for i in range(7):
            lo, hi = LIMITS[i][0] + MARGIN, LIMITS[i][1] - MARGIN
            x = a.q_cmd[i] + dq_cmd[i] * TICK_S
            x = clamp(x, lo, hi)
            x = clamp(x, q_meas[i] - MAX_LEAD, q_meas[i] + MAX_LEAD)
            if abs(x - a.q_cmd[i]) < 1e-9:
                dq_cmd[i] = 0.0
            q_new.append(x)
        # Stall detector: a motion is commanded but the arm does not follow -> control was interrupted
        # (a reflex stops torque control while the controller still shows 'active').
        now = time.time()
        if a.stall_t0 is None:
            a.stall_t0, a.stall_q = now, list(q_meas)
        elif max(abs(x - y) for x, y in zip(q_meas, a.stall_q)) > 0.003:
            a.stall_t0, a.stall_q = now, list(q_meas)
        elif now - a.stall_t0 > 1.5 and max(abs(c - m) for c, m in zip(q_new, q_meas)) > 0.6 * MAX_LEAD:
            a.motion = None
            a.stall_t0 = None
            a.fault = "手臂沒有跟著指令移動（控制已中斷，可能是觸發了保護）"
            return
        a.q_cmd = q_new
        # teleop: reach each point in one tick (less lag); everything else keeps the smoother 2-tick horizon
        a.send(q_new, dq_cmd, a.motion.get("horizon", 2 * TICK_S))

    def _stop_arm(self, a):
        """Brake to (measured position + short braking distance), not to the command,
        which leads the measurement by up to MAX_LEAD."""
        if a.motion is not None and a.q is not None and a.mode() == "hold":
            dq = a.dq or [0.0] * 7
            q_stop = []
            for i in range(7):
                lo, hi = LIMITS[i][0] + MARGIN, LIMITS[i][1] - MARGIN
                q_stop.append(clamp(a.q[i] + clamp(dq[i] * 0.1, -STOP_DIST, STOP_DIST), lo, hi))
            a.q_cmd = q_stop
            a.send(q_stop, [0.0] * 7, 0.3)
        if a.motion is not None and a.motion.get("kind") == "traj":
            a.traj_state = "stopped"
        a.motion = None

    def _base_loop(self):
        while True:
            cmd = None
            if self.base_cmd and time.time() - self.base_beat < self.base_deadman:
                cmd = self.base_cmd
            if cmd or self.base_was_moving:
                vx, vy, wz = cmd or (0.0, 0.0, 0.0)
                if SIM:
                    SIMULATOR.set_base_twist(vx, vy, wz)
                else:
                    m = TwistStamped()
                    m.header.stamp = self.node.get_clock().now().to_msg()
                    m.header.frame_id = "base"
                    m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = vx, vy, wz
                    self.base_pub.publish(m)
                self.base_was_moving = cmd is not None
            if cmd is None:
                self.base_cmd = None
            time.sleep(0.05)

    # ---------- API actions
    def state(self):
        self._sync_spine()
        arms = {}
        for n, a in self.arms.items():
            arms[n] = {
                "connected": a.connected(),
                "q": a.q, "dq": a.dq,
                "f_ext": a.f_ext if time.time() - a.f_stamp < 1.0 else None,
                "rate": a.rate if time.time() - a.rs_stamp < 1.0 else None,
                "robot_mode": a.robot_mode if time.time() - a.rs_stamp < 1.0 else None,
                "mode": a.mode(),
                "controller": a.jtc(),
                "controllers": a.controllers,
                "moving": a.motion is not None,
                "fci": self.desk["fci"].get(n, "?"),
                "poses": self.poses.get(n, {}),
                "fault": a.fault, "hw": a.hw,
                "tcp": self._tcp(a), "ik": a.ik, "note": a.note,
                "traj": getattr(a, "traj_state", None), "traj_k": getattr(a, "traj_k", None),
            }
        return {
            "arms": arms,
            "base": {"wheels": self.desk["wheels"], "moving": self.base_cmd is not None},
            "spine": SPINE.snapshot(),
            "odom": self.odometry(), "traj_max": TRAJ_MAX,
            "limits": LIMITS, "margin": MARGIN, "jog_max": JOG_MAX,
            "base_lin_max": BASE_LIN_MAX, "base_ang_max": BASE_ANG_MAX,
            "ik_ok": IK is not None, "ik_err": IK_ERR, "ik_kind": IK_KIND, "cart_lin_max": CART_LIN_MAX, "arm_gap_min": ARM_GAP_MIN,
            "sim": any(a.jtc() == "ui_arm_controller_sim" for a in self.arms.values()),
            "mujoco": SIMULATOR.info() if SIM else None,
        }

    def set_mode(self, arm, mode):
        a = self.arms[arm]
        with self.lock:
            self._stop_arm(a)
        c = a.jtc()
        if mode == "hold":
            if not c:
                return False, "沒有載入 ui_arm_controller（run_arm.sh 有在跑嗎？）"
            return a.switch([c], [GUIDE])
        if mode == "guide":
            return a.switch([GUIDE], [x for x in CONTROLLERS if x in a.controllers])
        if mode == "off":
            return a.switch([], [GUIDE] + [x for x in CONTROLLERS if x in a.controllers])
        return False, "unknown mode"

    def _begin(self, a, motion, exclusive=True):
        if not a.connected():
            return False, "沒有收到關節狀態"
        if a.mode() != "hold":
            return False, "先切到「保持」模式"
        # only one arm moves at a time -- except in teleop, where both arms may follow their controllers
        for other in self.arms.values():
            if other is not a and other.motion is not None:
                if exclusive or not (other.motion.get("kind") == "teleop" or other.motion.get("pair")):
                    self._stop_arm(other)
        if a.motion is None or a.motion.get("kind") != motion["kind"] or \
                a.motion.get("joint") != motion.get("joint") or a.motion.get("dir") != motion.get("dir") or \
                a.motion.get("target") != motion.get("target"):
            if a.motion is None:
                a.q_cmd = list(a.q)
            a.motion = motion
            a.motion["q_rest"] = list(a.q_cmd)   # posture target (TMR_IK=*-null / *-posture): joints at the start
        else:
            a.motion.update(motion)      # same motion, refreshed parameters (speed, twist, servo target)
        a.note = ""
        a.last_beat = time.time()
        return True, "ok"

    def _ik_ready(self):
        if IK is None:
            return False, "IK 沒有載入：" + IK_ERR
        return True, ""

    def cart(self, arm, axis, direction, speed):
        """Cartesian jog of the flange along/about a TMR-base axis (x fwd, y left, z up). Deadman-gated."""
        ok, msg = self._ik_ready()
        if not ok:
            return ok, msg
        if axis not in range(6) or direction not in (-1, 1):
            return False, "bad axis"
        lin = clamp(float(speed), 0.005, CART_LIN_MAX)
        tw = [0.0] * 6
        tw[axis] = direction * (lin if axis < 3 else min(lin * 5.0, CART_ANG_MAX))
        a = self.arms[arm]
        with self.lock:
            return self._begin(a, {"kind": "cart", "joint": axis, "dir": direction, "twist": tw})

    def servo(self, arm, pos, quat, lin, ang, pair=False):
        """Move the flange toward a target pose in the TMR base frame (pos m, quat xyzw). Deadman-gated:
        the caller must keep sending. Meant for teleoperation input. pair=True lets both arms servo at the
        same time (an external teleop source driving both, e.g. quest_relay_bridge.py); otherwise starting
        one arm stops the other."""
        ok, msg = self._ik_ready()
        if not ok:
            return ok, msg
        if pair and self.teleop is not None and self.teleop.alive():
            return False, "Quest 頭盔正在遙操，不接受雙臂 servo"
        try:
            p = np.array([float(x) for x in pos]); qx, qy, qz, qw = [float(x) for x in quat]
            assert p.shape == (3,) and np.all(np.isfinite(p))
            n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            assert 0.9 < n < 1.1
            pose = pin.SE3(pin.Quaternion(qw / n, qx / n, qy / n, qz / n).toRotationMatrix(), p)
        except Exception:  # noqa: BLE001
            return False, "bad pose"
        a = self.arms[arm]
        with self.lock:
            return self._begin(a, {"kind": "servo", "pose": pose, "pair": bool(pair),
                                   "lin": clamp(float(lin), 0.005, CART_LIN_MAX),
                                   "ang": clamp(float(ang), 0.02, CART_ANG_MAX)}, exclusive=not pair)

    def _tcp(self, a):
        if IK is None or a.q is None:
            return None
        with self.lock:
            T = IK.fk(a.name, a.q)
        q = pin.Quaternion(T.rotation)
        return {"pos": [round(float(x), 4) for x in T.translation],
                "quat": [round(float(x), 5) for x in (q.x, q.y, q.z, q.w)],
                "rpy": [round(float(x), 4) for x in pin.rpy.matrixToRpy(T.rotation)]}

    def jog(self, arm, joint, direction, speed):
        a = self.arms[arm]
        if joint not in range(7) or direction not in (-1, 1):
            return False, "bad jog"
        speed = clamp(float(speed), 0.01, JOG_MAX)
        with self.lock:
            return self._begin(a, {"kind": "jog", "joint": joint, "dir": direction, "speed": speed})

    def goto(self, arm, pose, speed=0.10):
        a = self.arms[arm]
        q = self.poses.get(arm, {}).get(pose)
        if not q:
            return False, "找不到姿勢"
        for i, x in enumerate(q):
            lo, hi = LIMITS[i][0] + MARGIN, LIMITS[i][1] - MARGIN
            if not lo <= x <= hi:
                return False, f"J{i + 1} 超出限制"
        with self.lock:
            return self._begin(a, {"kind": "goto", "target": list(q), "speed": clamp(float(speed), 0.01, GOTO_MAX)})

    def traj(self, arms, dt):
        """Play a planned joint trajectory on one or both arms at once: arms = {name: [[7 joint angles], ...]},
        points dt seconds apart (all arms the same length of time). Checked before anything moves: joint limits,
        speed (TRAJ_MAX), and that each path starts where its arm is. Runs only while /api/traj/beat keeps coming."""
        try:
            dt = float(dt)
            plan = {n: [[float(x) for x in q] for q in Q] for n, Q in arms.items()}
        except Exception:  # noqa: BLE001
            return False, "bad trajectory"
        if not plan or not 0.02 <= dt <= 2.0:
            return False, "bad trajectory"
        for n, Q in plan.items():
            if n not in self.arms or not 2 <= len(Q) <= 5000 or any(len(q) != 7 for q in Q):
                return False, "bad trajectory"
            a = self.arms[n]
            if not a.connected():
                return False, f"{n}: 沒有收到關節狀態"
            if a.mode() != "hold":
                return False, f"{n}: 先切到「保持」模式"
            if a.fault:
                return False, f"{n}: {a.fault}"
            if max(abs(x - y) for x, y in zip(Q[0], a.q)) > TRAJ_START_TOL:
                return False, f"{n}: 軌跡起點和手臂目前位置不同"
            for k, q in enumerate(Q):
                for i, x in enumerate(q):
                    if not math.isfinite(x) or not LIMITS[i][0] + MARGIN - 1e-6 <= x <= LIMITS[i][1] - MARGIN + 1e-6:
                        return False, f"{n}: 第 {k} 點 J{i + 1} 超出限制"
                if k and max(abs(x - y) for x, y in zip(q, Q[k - 1])) / dt > TRAJ_MAX * 1.001:
                    return False, f"{n}: 第 {k} 點速度超過 {TRAJ_MAX:.2f} rad/s"
        now = time.time()
        with self.lock:
            self.base_cmd = None
            for a in self.arms.values():
                self._stop_arm(a)
            for n, Q in plan.items():
                a = self.arms[n]
                a.q_cmd = list(a.q)
                a.motion = {"kind": "traj", "pair": True, "Q": Q, "dt": dt, "t0": now, "timeout": TRAJ_TIMEOUT}
                a.traj_state, a.traj_k = "running", 0
                a.note = ""
                a.last_beat = now
        return True, "ok"

    def traj_beat(self):
        now = time.time()
        with self.lock:
            for a in self.arms.values():
                if a.motion is not None and a.motion.get("kind") == "traj":
                    a.last_beat = now
        return True, "ok"

    def stop(self, arm=None):
        with self.lock:
            for n, a in self.arms.items():
                if arm in (None, n):
                    self._stop_arm(a)
        if arm is None:
            self.base_cmd = None
        return True, "stopped"

    def recover(self, arm):
        a = self.arms[arm]
        with self.lock:
            self._stop_arm(a)
        return a.recover()

    def spine(self, d):
        act = d.get("action")
        if act == "on":
            return SPINE.switch(True)
        if act == "off":
            return SPINE.switch(False)
        if act == "reset":
            return SPINE.fault_reset()
        if act == "stop":
            return SPINE.stop()
        if act == "move":
            return SPINE.move_to(d.get("position"), d.get("velocity", 20))
        if act == "step":
            return SPINE.step(d.get("delta"), d.get("velocity", 20))
        return False, "unknown spine action"

    def base(self, vx, vy, wz, deadman=DEADMAN_S, src="ui"):
        vx = clamp(float(vx), -BASE_LIN_MAX, BASE_LIN_MAX)
        vy = clamp(float(vy), -BASE_LIN_MAX, BASE_LIN_MAX)
        wz = clamp(float(wz), -BASE_ANG_MAX, BASE_ANG_MAX)
        with self.lock:
            for a in self.arms.values():
                self._stop_arm(a)
        self.base_cmd = (vx, vy, wz)
        self.base_deadman, self.base_src = deadman, src
        self.base_beat = time.time()
        return True, "ok"

    def sim_reset(self):
        """Simulation only: everything back to the start (home pose, base at the origin, Spine off, controllers off)."""
        if not SIM:
            return False, "只有模擬可以重設"
        self.stop()
        with self.lock:
            SIMULATOR.reset()
            for a in self.arms.values():
                a.motion, a.note, a.ik = None, "", None
                a.switch([], list(a.controllers))
                a.recover()
        return True, "模擬已重設"

    def gripper(self, arm, close, width=None):
        """Franka Hand open/close, or to a width (m, 0..0.08) when given. Simulation only for now: the real
        gripper (model still undecided) is not wired."""
        if SIM:
            w = (0.0 if close else 0.08) if width is None else clamp(float(width), 0.0, 0.08)
            SIMULATOR.set_gripper(arm, w)
            return True, "ok"
        return False, "真機夾爪尚未接上"

    # ---------- Quest teleoperation: one headset at a time, all limits applied here (see teleop.py)
    def teleop_open(self):
        with self.lock:
            if self.teleop is not None and self.teleop.alive():
                return None, "已有另一個頭盔在遙操"
            self.teleop = teleop.TeleopSession()
            return self.teleop, "ok"

    def teleop_close(self, sess):
        with self.lock:
            if self.teleop is not sess:
                return
            self.teleop = None
            for a in self.arms.values():
                if a.motion is not None and a.motion.get("kind") == "teleop":
                    self._stop_arm(a)
        if self.base_src == "teleop":
            self.base_cmd = None

    def teleop_feed(self, sess, msg):
        if self.teleop is not sess:
            return
        flange = {}
        with self.lock:
            for n, a in self.arms.items():
                if IK is None or not a.connected() or a.mode() != "hold":
                    flange[n] = None
                    continue
                T = IK.fk(n, a.q)
                flange[n] = (T.translation.copy(), T.rotation.copy())
        out = sess.feed(msg, flange)
        sess.events = (getattr(sess, "events", []) + out["events"])[-5:]
        vx, vy, wz = out["base"] or (0.0, 0.0, 0.0)
        if sess.base_active:
            self.base(vx * BASE_LIN_MAX, vy * BASE_LIN_MAX, wz * BASE_ANG_MAX, deadman=teleop.TIMEOUT_S, src="teleop")
        elif self.base_src == "teleop":
            self.base_cmd = None
        for side, tgt in out["arms"].items():
            a = self.arms[side]
            with self.lock:
                if tgt is None:
                    if a.motion is not None and a.motion.get("kind") == "teleop":
                        self._stop_arm(a)
                    continue
                p, R = tgt
                v_ff, w_ff = sess.target_velocity(side)
                self._begin(a, {"kind": "teleop", "pose": pin.SE3(R, p), "lin": teleop.TELEOP_LIN_MAX,
                                "ang": teleop.TELEOP_ANG_MAX, "timeout": teleop.TIMEOUT_S, "kp": teleop.KP,
                                "horizon": teleop.HORIZON_TICKS * TICK_S,
                                "v_ff": v_ff, "w_ff": w_ff}, exclusive=False)
        for side, close in out["gripper"].items():
            self.gripper(side, close)

    def teleop_status(self, sess):
        arms = {}
        for n, a in self.arms.items():
            arms[n] = {"mode": a.mode(), "engaged": sess.engaged(n), "moving": a.motion is not None,
                       "fault": a.fault, "note": a.note, "gap": (a.ik or {}).get("gap"), "closed": sess.closed[n]}
        return {"type": "status", "arms": arms, "base": sess.base_active, "calibrated": sess.calibrated,
                "stopped": sess.stopped, "events": getattr(sess, "events", []), "sim": SIM,
                "spine": SPINE.snapshot().get("pos")}

    def save_pose(self, arm, name):
        a = self.arms[arm]
        name = str(name).strip()[:40]
        if not name:
            return False, "請輸入名稱"
        if not a.connected():
            return False, "沒有收到關節狀態"
        self.poses.setdefault(arm, {})[name] = [round(x, 5) for x in a.q]
        self._save_poses()
        return True, "saved"

    def delete_pose(self, arm, name):
        self.poses.get(arm, {}).pop(name, None)
        self._save_poses()
        return True, "deleted"


UI = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype, cache="max-age=3600"):
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---- WebSocket (RFC 6455, just what the teleop page needs: text frames, ping, close)
    def _ws_recv(self):
        hdr = self.rfile.read(2)
        if len(hdr) < 2:
            return 8, b""
        op, ln = hdr[0] & 0x0F, hdr[1] & 0x7F
        if ln == 126:
            ln = int.from_bytes(self.rfile.read(2), "big")
        elif ln == 127:
            ln = int.from_bytes(self.rfile.read(8), "big")
        if ln > 1 << 20:
            return 8, b""
        mask = self.rfile.read(4) if hdr[1] & 0x80 else None
        data = self.rfile.read(ln)
        if mask:
            data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        return op, data

    def _ws_send(self, obj, op=1):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
        n = len(data)
        head = bytes([0x80 | op]) + (bytes([n]) if n < 126 else (bytes([126]) + n.to_bytes(2, "big") if n < 65536
                                                                  else bytes([127]) + n.to_bytes(8, "big")))
        self.wfile.write(head + data)
        self.wfile.flush()

    def _teleop_ws(self):
        key = self.headers.get("Sec-WebSocket-Key", "")
        acc = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.wfile.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          f"Sec-WebSocket-Accept: {acc}\r\n\r\n").encode())
        self.wfile.flush()
        self.close_connection = True
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sess, msg = UI.teleop_open()
        if sess is None:
            self._ws_send({"type": "error", "msg": msg})
            self._ws_send(b"", op=8)
            return
        self._ws_send({"type": "hello", "sim": SIM, "timeout_s": teleop.TIMEOUT_S, "lin_max": teleop.TELEOP_LIN_MAX})
        last_status = 0.0
        try:
            while True:
                op, data = self._ws_recv()
                if op == 8:
                    break
                if op == 9:
                    self._ws_send(data, op=10)
                    continue
                if op != 1:
                    continue
                try:
                    m = json.loads(data)
                except ValueError:
                    continue
                if m.get("type") == "input":
                    t0 = time.perf_counter()
                    UI.teleop_feed(sess, m)
                    self._ws_send({"type": "ack", "seq": m.get("seq"), "t": m.get("t"),
                                   "srv_ms": round((time.perf_counter() - t0) * 1000, 2)})
                if time.time() - last_status > 0.1:
                    last_status = time.time()
                    self._ws_send(UI.teleop_status(sess))
        except (ConnectionError, OSError, ssl.SSLError):
            pass
        finally:
            UI.teleop_close(sess)

    def _proxy_cam(self, path):
        """Camera streams through this server, so the HTTPS teleop page can show them (no mixed content)."""
        try:
            up = urllib.request.urlopen(f"http://127.0.0.1:{CAM_PORT}/{path}", timeout=5)
        except Exception:  # noqa: BLE001
            return self._json({"error": "camera server not reachable"}, 502)
        self.send_response(200)
        self.send_header("Content-Type", up.headers.get("Content-Type", "application/octet-stream"))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                chunk = up.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except (ConnectionError, OSError):
            pass
        finally:
            up.close()

    def do_GET(self):
        if self.path == "/ws/teleop" and self.headers.get("Upgrade", "").lower() == "websocket":
            return self._teleop_ws()
        if self.path.startswith("/cam/"):
            return self._proxy_cam(self.path[len("/cam/"):])
        if self.path.split("?")[0] == "/q" and HTTPS_PORT:
            # short address to type in the headset: http://<host>:8080/q -> https://<host>:8443/quest
            host = (self.headers.get("Host") or "localhost").rsplit(":", 1)[0]
            self.send_response(302)
            self.send_header("Location", f"https://{host}:{HTTPS_PORT}/quest")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.split("?")[0] == "/quest":
            return self._file(os.path.join(HERE, "web", "quest.html"), "text/html; charset=utf-8", cache="no-store")
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "web", "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            self._json(UI.state())
        elif self.path == "/api/teleop":
            # read-only diagnostics of the headset session (what the headset HUD shows, plus raw input flags)
            s = UI.teleop
            if s is None:
                self._json({"session": False})
            else:
                st = UI.teleop_status(s)
                st.update(session=True, msgs=s.n, last_msg_age_s=round(time.time() - s.last_msg, 3),
                          grip=dict(s.grip), alive=s.alive())
                self._json(st)
        elif self.path == "/api/scene":
            self._json(UI.scene())
        elif self.path == "/api/rho/obs":
            self._json(UI.rho_obs())
        elif self.path == "/api/scene/model":
            self._json({"ok": SCENE is not None, "msg": SCENE_ERR, "objects": SCENE.describe() if SCENE else []})
        elif MESH_RE.match(self.path) and SCENE is not None and SCENE.mesh_path(int(MESH_RE.match(self.path).group(1))):
            self._file(SCENE.mesh_path(int(MESH_RE.match(self.path).group(1))), "model/stl")
        elif VENDOR_RE.match(self.path) and os.path.isfile(os.path.join(HERE, "web", "vendor", VENDOR_RE.match(self.path).group(1))):
            self._file(os.path.join(HERE, "web", "vendor", VENDOR_RE.match(self.path).group(1)), "text/javascript")
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            d = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._json({"ok": False, "msg": "bad json"}, 400)
        arm = d.get("arm")
        if arm is not None and arm not in ARMS:
            return self._json({"ok": False, "msg": "bad arm"}, 400)
        p = self.path
        try:
            if p == "/api/stop":
                ok, msg = UI.stop(arm)
                if d.get("all"):          # the red stop button / space bar: also quick-stop a moving spine
                    ok2, msg2 = SPINE.stop_if_moving()
                    if not ok2:
                        ok, msg = False, msg2
            elif p == "/api/rho/pred":
                ok, msg = UI.rho_pred(d)
            elif p == "/api/rho/task":
                UI.rho["task"] = str(d.get("task", ""))[:300]
                ok, msg = True, "ok"
            elif p == "/api/recover":
                ok, msg = UI.recover(arm) if arm else (False, "bad arm")
            elif p == "/api/spine":
                ok, msg = UI.spine(d)
            elif p == "/api/mode":
                ok, msg = UI.set_mode(arm, d.get("mode"))
            elif p == "/api/cart":
                ok, msg = UI.cart(arm, int(d.get("axis", -1)), int(d.get("dir", 0)), d.get("speed", 0.03))
            elif p == "/api/servo":
                ok, msg = UI.servo(arm, d.get("pos"), d.get("quat"), d.get("lin", 0.05), d.get("ang", 0.3),
                                   pair=bool(d.get("pair")))
            elif p == "/api/jog":
                ok, msg = UI.jog(arm, int(d.get("joint", -1)), int(d.get("dir", 0)), d.get("speed", 0.1))
            elif p == "/api/goto":
                ok, msg = UI.goto(arm, d.get("pose"), d.get("speed", 0.10))
            elif p == "/api/sim/reset":
                ok, msg = UI.sim_reset()
            elif p == "/api/gripper":
                ok, msg = UI.gripper(arm, bool(d.get("close")), d.get("width")) if arm else (False, "bad arm")
            elif p == "/api/base":
                ok, msg = UI.base(d.get("vx", 0), d.get("vy", 0), d.get("wz", 0),
                                  deadman=clamp(float(d.get("deadman", DEADMAN_S)), 0.05, 0.5), src=str(d.get("src", "ui")))
            elif p == "/api/traj":
                ok, msg = UI.traj(d.get("arms") or {}, d.get("dt", 0))
            elif p == "/api/traj/beat":
                ok, msg = UI.traj_beat()
            elif p == "/api/pose/save":
                ok, msg = UI.save_pose(arm, d.get("name", ""))
            elif p == "/api/pose/delete":
                ok, msg = UI.delete_pose(arm, d.get("name", ""))
            else:
                return self._json({"ok": False, "msg": "not found"}, 404)
        except Exception as e:  # report, keep serving
            ok, msg = False, f"{type(e).__name__}: {e}"
        self._json({"ok": ok, "msg": msg})


def ensure_cert():
    """Self-signed certificate for the HTTPS listener (the Quest browser asks once to accept it)."""
    crt, key = os.path.join(CERT_DIR, "tmr_ui.crt"), os.path.join(CERT_DIR, "tmr_ui.key")
    if os.path.isfile(crt) and os.path.isfile(key):
        return crt, key
    os.makedirs(CERT_DIR, exist_ok=True)
    ips = {"127.0.0.1", "172.16.16.50"}
    try:
        ips |= set(subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout.split())
    except Exception:  # noqa: BLE001
        pass
    san = ",".join(["DNS:localhost", f"DNS:{socket.gethostname()}"] + [f"IP:{ip}" for ip in sorted(ips) if ":" not in ip])
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650", "-subj", "/CN=tmr-ui",
                    "-addext", f"subjectAltName={san}", "-keyout", key, "-out", crt], check=True, capture_output=True)
    return crt, key


def main():
    global UI
    UI = Ui()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print(f"TMR UI on http://{'localhost' if SIM else '172.16.16.50'}:{PORT}" + ("  (MuJoCo simulation)" if SIM else ""), flush=True)
    if HTTPS_PORT:
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(*ensure_cert())
            srv_tls = ThreadingHTTPServer(("0.0.0.0", HTTPS_PORT), Handler)
            srv_tls.daemon_threads = True
            # handshake in the request thread, so one slow client cannot block accept()
            srv_tls.socket = ctx.wrap_socket(srv_tls.socket, server_side=True, do_handshake_on_connect=False)
            threading.Thread(target=srv_tls.serve_forever, daemon=True).start()
            print(f"Quest teleop on https://<this machine>:{HTTPS_PORT}/quest", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"HTTPS not started: {type(e).__name__}: {e}", flush=True)
    try:
        srv.serve_forever()
    finally:
        UI.stop()
        time.sleep(0.2)
        if not SIM:
            rclpy.shutdown()


if __name__ == "__main__":
    main()
