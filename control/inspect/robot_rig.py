"""The rack inspection's connection to the robot: the same planning and sensing code as the simulation
(sim/inspect/rack_inspect.py), with every motion and every image going through the control server.

    rack_inspect.Rig         MuJoCo is the robot: joints, base, Spine and images come from the simulator
    RobotRig (this file)     the robot is behind server.py (port 8080) and camera.py (port 8081):

      joint angles, Spine     GET  /api/state            (50 Hz measured state)
      base pose               GET  /api/state  "odom"    (odometry; the world frame is fixed at start-up, see `start`)
      arm motion              POST /api/traj             the whole planned path of one or both arms, played by the
                                                         server under its limits, kept alive by /api/traj/beat
      base motion             POST /api/base             body twist, resent every 50 ms (server deadman)
      Spine                   POST /api/spine            absolute move in mm
      wrist images            GET  /rgbd/<side>_wrist.npz   colour + depth (camera.py)

MuJoCo stays in use as a library: the model of the robot and the rack is what the planners check collisions and
solve inverse kinematics in. Nothing is simulated here; `self.d` only mirrors the measured state.

The server's speed limit is lower than the simulation's (TRAJ_MAX, 0.30 rad/s on the robot against 0.8), so planned
paths are stretched in time; the planning code keeps its own clock (`d.time`), which runs slower than the wall clock
while a path is played, so that images are still taken when the arm has arrived and settled.

Simulation of this whole path: control/run_sim.sh with TMR_SIM_SCENE=inspect (see control/inspect/README.md).
"""
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict

import cv2
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "sim", "inspect"))
import rack_inspect as ri  # noqa: E402

SIDES = ri.SIDES
SLICE = 0.05               # s, how often commands are resent and the state is read
STOW_TOL = 0.05            # rad, the arms must start this close to the stowed pose
FAR = 20.0                 # m, depth given to pixels without data (the simulation's far background)


class RobotError(RuntimeError):
    """The robot did not do what was asked (fault, refused command, lost connection). Everything is stopped."""


class RobotRig(ri.Rig):
    RENDER = False
    _traj, _traj_rate = None, 1.0

    def __init__(self, server="http://127.0.0.1:8080", cam="http://127.0.0.1:8081", start=(0.0, 0.0, 0.0),
                 confirm=False, seed=0, log=print):
        """start: where the robot stands when this is created, (x, y, yaw) in the inspection world frame (the
        rack's map position is build_server_rack.RACK_POS in that frame). Odometry is anchored to it."""
        super().__init__(seed)
        self.server, self.camurl, self.confirm, self.say = server.rstrip("/"), cam.rstrip("/"), confirm, log
        m = self.m
        # wrist cameras: mount (hand-eye calibration) and intrinsics from cameras.json
        cfg = json.load(open(os.path.join(os.path.dirname(HERE), "cameras.json")))
        self.cam_K = {}
        for s in SIDES:
            e = cfg.get(f"{s}_wrist")
            if e is None:
                raise RobotError(f"cameras.json has no {s}_wrist camera")
            c = self.cam[s]
            m.cam_pos[c], m.cam_quat[c] = e["mount"]["xyz"], e["mount"]["quat_wxyz"]
            fx, fy, cx, cy = e["depth_K"]
            self.cam_K[s] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        st = self._get("/api/state")
        lim, mg = np.array(st["limits"]), st["margin"] + 0.01
        for s in SIDES:                       # plan inside the server's joint limits, not the model's
            self.lo[s], self.hi[s] = np.maximum(self.lo[s], lim[:, 0] + mg), np.minimum(self.hi[s], lim[:, 1] - mg)
        sp = st["spine"]                      # and inside the Spine's own limits (mm)
        self.sp_range = np.array([max(self.sp_range[0], sp["lo"] / 1000.0), min(self.sp_range[1], sp["hi"] / 1000.0)])
        self.traj_max = float(st["traj_max"])
        self.rate = min(1.0, self.traj_max / ri.ARM_QD)        # planning clock / wall clock while a path plays
        # what the planning code expects from a Rig
        self.bias = np.eye(4)
        self.noise = (0.0, 0.0)
        self.gt = defaultdict(lambda: None)
        self.stats = {}
        self.seg = {s: None for s in SIDES}
        self._traj, self._traj_rate = None, 1.0
        self.twist, self.base_v = np.zeros(3), np.zeros(3)
        self._moving = False
        self.last_view = {s: np.zeros((ri.CAM_H, ri.CAM_W, 3), np.uint8) for s in SIDES}
        self.caption, self.phase = [], ""
        self.d.time = 0.0
        self.W_odom = None
        self._odom_prev = None
        self.sync(first=True)
        od = self._odom_raw
        self.W_odom = ri.pose2d(*start) @ np.linalg.inv(ri.pose2d(*od))
        self.sync()
        self.q_ref = {s: self.d.qpos[self.qa[s]].copy() for s in SIDES}
        self.qd_ref = {s: np.zeros(7) for s in SIDES}
        self.sp_ref = self.sp_target = float(self.d.qpos[self.sp_q])
        self._alive = time.time()
        threading.Thread(target=self._beat_loop, daemon=True, name="traj-beat").start()

    def _beat_loop(self):
        """Keep a playing path alive while the main thread is busy with something slow (fetching an image, image
        processing). Stops beating by itself when the main thread has not come back for 3 s, so a hung program
        still lets the server's deadman brake the arms."""
        while True:
            time.sleep(0.15)
            if self._traj is not None and time.time() - self._alive < 3.0:
                try:
                    self._post("/api/traj/beat", {}, check=False)
                except RobotError:
                    pass

    # ------------------------------------------------------------------ HTTP
    def _get(self, path, base=None, raw=False, timeout=10.0):
        try:
            with urllib.request.urlopen((base or self.server) + path, timeout=timeout) as r:
                b = r.read()
        except (urllib.error.URLError, OSError) as e:
            raise RobotError(f"no answer from {(base or self.server) + path}: {e}") from None
        return b if raw else json.loads(b)

    def _post(self, path, body, check=True):
        req = urllib.request.Request(self.server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as r:
                out = json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            raise RobotError(f"no answer from {self.server + path}: {e}") from None
        if check and not out.get("ok"):
            raise RobotError(f"{path} refused: {out.get('msg')}")
        return out

    def stop_all(self):
        try:
            self._post("/api/stop", {"all": True}, check=False)
        except RobotError:
            pass

    # ------------------------------------------------------------------ state
    def sync(self, first=False):
        """Measured joints, Spine height and odometry into the mirror `self.d`. Raises on a fault."""
        self._alive = time.time()
        st = self._get("/api/state")
        d = self.d
        for s in SIDES:
            a = st["arms"][s]
            if not a["connected"] or a["q"] is None:
                raise RobotError(f"{s} arm: no joint state")
            if a["fault"]:
                raise RobotError(f"{s} arm: {a['fault']}")
            if a["mode"] != "hold":
                raise RobotError(f"{s} arm is in mode '{a['mode']}': switch it to hold in the console first")
            d.qpos[self.qa[s]] = a["q"]
        sp = st["spine"]
        if not sp.get("ok") or sp.get("pos") is None:
            raise RobotError("no Spine state")
        if first and sp["state"] != "SwitchedOn":
            raise RobotError(f"Spine is {sp['state']}: switch it on in the console first")
        d.qpos[self.sp_q] = sp["pos"] / 1000.0
        od = st["odom"]
        if od["pose"] is None or (od["age"] is not None and od["age"] > 1.0):
            raise RobotError(f"no odometry ({od['source']}): the inspection cannot drive without it")
        self._odom_raw = od["pose"]
        if self.W_odom is not None:
            B = self.W_odom @ ri.pose2d(*od["pose"])
            now = time.time()
            pose = np.array([B[0, 3], B[1, 3], ri.yaw_of(B)])
            if self._odom_prev is not None and now - self._odom_prev[0] > 1e-3:
                t0, p0 = self._odom_prev
                dp = pose - p0
                dp[2] = ri.wrap(dp[2])
                c, s_ = np.cos(pose[2]), np.sin(pose[2])
                v = np.array([c * dp[0] + s_ * dp[1], -s_ * dp[0] + c * dp[1], dp[2]]) / (now - t0)
                self.base_v = 0.5 * self.base_v + 0.5 * v
            self._odom_prev = (now, pose)
            d.qpos[self.bq] = pose
        self._state = st
        return st

    def base_true(self):
        """The base pose in the inspection world frame, from odometry (there is no truth on the robot)."""
        return ri.pose2d(*(self.d.qpos[self.bq]))

    def rack_true(self):
        return None

    def reset(self, level=None, rng=None):
        raise RobotError("RobotRig cannot be reset: it mirrors the robot")

    # ------------------------------------------------------------------ clock: keep commands alive while waiting
    def step(self, n=1):
        dt = self.m.opt.timestep
        left = n * dt
        while left > 1e-9:
            t0 = time.time()
            rate = self._traj_rate if self._traj is not None else 1.0
            piece = min(left, SLICE * rate)
            if self._traj is not None:
                self._post("/api/traj/beat", {})
            tw = self.twist
            if np.any(np.abs(tw) > 1e-4):
                self._post("/api/base", {"vx": float(tw[0]), "vy": float(tw[1]), "wz": float(tw[2]), "deadman": 0.4,
                                         "src": "inspect"})
                self._moving = True
            elif self._moving:
                self._post("/api/base", {"vx": 0.0, "vy": 0.0, "wz": 0.0, "deadman": 0.1, "src": "inspect"})
                self._moving = False
            st = self.sync()
            if self._traj is not None:
                for s in SIDES:
                    if st["arms"][s]["traj"] == "stopped":
                        self._traj = None
                        raise RobotError(f"{s} arm stopped during a planned path: {st['arms'][s]['note'] or 'see the console'}")
            time.sleep(max(0.0, piece / rate - (time.time() - t0)))
            self.d.time += piece
            left -= piece

    # ------------------------------------------------------------------ arms
    def _ask(self, what):
        if self.confirm:
            if input(f"[inspect] {self.phase}: {what}. Enter = go, anything else = stop: ").strip():
                raise RobotError("stopped by the operator")

    def _send_traj(self, arms, dt):
        """arms: {side: [n, 7]}. Stretch dt until the fastest joint is inside the server's limit; returns dt used."""
        vmax = max(float(np.max(np.abs(np.diff(np.asarray(Q), axis=0)))) for Q in arms.values()) / dt
        if vmax > 0.98 * self.traj_max:
            dt *= vmax / (0.98 * self.traj_max)
        for s, Q in arms.items():
            q = np.asarray(self._state["arms"][s]["q"])
            if np.max(np.abs(np.asarray(Q[0]) - q)) > 0.04:
                raise RobotError(f"{s} arm is not where the plan starts (off by {np.max(np.abs(np.asarray(Q[0]) - q)):.3f} rad)")
        self._post("/api/traj", {"arms": {s: np.asarray(Q).tolist() for s, Q in arms.items()}, "dt": dt})
        return dt

    def _wait_traj(self, sides, timeout):
        t_end = time.time() + timeout
        while time.time() < t_end:
            self._post("/api/traj/beat", {})
            st = self.sync()
            states = [st["arms"][s]["traj"] for s in sides]
            if any(x == "stopped" for x in states):
                raise RobotError("an arm stopped during a planned path: " + "; ".join(st["arms"][s]["note"] or "" for s in sides))
            if all(x == "done" for x in states):
                return
            time.sleep(SLICE)
        self.stop_all()
        raise RobotError("planned path did not finish in time")

    def move_arms(self, goals, settle=0.4):
        """Straight joint-space moves (minimum jerk) of one or both arms, like Rig.move_arms."""
        self.sync()
        goals = {s: np.asarray(q, float) for s, q in goals.items()}
        dq = max(float(np.max(np.abs(q - self.q_ref[s]))) for s, q in goals.items())
        if dq > 1e-4:
            dur = max(1.875 * dq / (0.95 * self.traj_max), 0.6)
            n = int(np.ceil(dur / 0.04)) + 1
            u = np.array([ri.min_jerk(x)[0] for x in np.linspace(0, 1, n)])
            arms = {s: self.q_ref[s][None] + u[:, None] * (q - self.q_ref[s])[None] for s, q in goals.items()}
            self._ask(f"move {', '.join(goals)} arm ({np.degrees(dq):.0f} deg, {dur:.1f} s)")
            dt = self._send_traj(arms, dur / (n - 1))
            self._wait_traj(list(goals), dt * (n - 1) + 5.0)
            self.d.time += dur * self.rate
        for s, q in goals.items():
            self.q_ref[s], self.qd_ref[s] = q.copy(), np.zeros(7)
        self.step(int(settle / self.m.opt.timestep))

    @property
    def traj(self):
        return self._traj

    @traj.setter
    def traj(self, value):
        """rack_inspect.play() sets (t0, Q) to start a timed two-arm plan (points ri.TICK apart on the planning
        clock) and None when it has waited it out."""
        if value is None:
            if self._traj is not None:
                self._wait_traj(SIDES, 10.0)
            self._traj = None
            return
        _, Q = value
        self.sync()
        self._ask(f"play a planned two-arm path ({len(Q[0])} points, about {(len(Q[0]) - 1) * ri.TICK / self.rate:.0f} s)")
        dt = self._send_traj({s: Q[i] for i, s in enumerate(SIDES)}, ri.TICK / self.rate)
        self._traj_rate = ri.TICK / dt
        self._traj = value

    # ------------------------------------------------------------------ Spine
    def move_spine(self, h):
        h = float(np.clip(h, *self.sp_range))
        mm = int(round(h * 1000))
        self.sync()
        if abs(self._state["spine"]["pos"] - mm) >= 1.5:
            self._ask(f"move the Spine to {mm} mm")
            self._post("/api/spine", {"action": "move", "position": mm, "velocity": int(ri.SPINE_V * 1000)})
            t_end = time.time() + 60.0
            seen, still = self._state["spine"]["pos"], time.time()
            while True:
                time.sleep(0.2)
                pos = self.sync()["spine"]["pos"]
                if abs(pos - mm) < 1.5:
                    break
                if abs(pos - seen) > 0.2:
                    seen, still = pos, time.time()
                if time.time() - still > 5.0 or time.time() > t_end:
                    raise RobotError(f"Spine did not reach {mm} mm (at {pos:.0f} mm)")
            time.sleep(0.5)
            self.sync()
        self.sp_ref = self.sp_target = float(self.d.qpos[self.sp_q])
        self.d.time += 0.5

    # ------------------------------------------------------------------ base
    def drive(self, goal, tol=(0.01, np.radians(0.5)), timeout=120.0, turn_first=False):
        self._ask(f"drive to x {goal[0]:.2f} y {goal[1]:.2f} yaw {np.degrees(goal[2]):.0f} deg")
        ok = super().drive(goal, tol=tol, timeout=timeout, turn_first=turn_first)
        if not ok:
            self.say(f"[inspect] {self.phase}: drive ended outside its tolerance")
        return ok

    # ------------------------------------------------------------------ cameras
    def capture(self, side):
        """Colour (uint8) + depth (m) of a wrist camera, resampled to the planning model's intrinsics."""
        for _ in range(40):                    # images only with the arm at rest
            dq = self.sync()["arms"][side]["dq"]
            if dq is None or max(abs(x) for x in dq) < 0.02:
                break
            time.sleep(0.05)
        z = np.load(io.BytesIO(self._get(f"/rgbd/{side}_wrist.npz", base=self.camurl, raw=True, timeout=15.0)))
        rgb, dep = z["rgb"], z["depth_mm"].astype(np.float32) / 1000.0
        dep[dep <= 0] = FAR
        fx, fy, cx, cy = z["K"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        if rgb.shape[:2] != (ri.CAM_H, ri.CAM_W) or not np.allclose(K, self.K, atol=0.05):
            H = self.K @ np.linalg.inv(K)
            rgb = cv2.warpPerspective(rgb, H, (ri.CAM_W, ri.CAM_H), flags=cv2.INTER_LINEAR)
            dep = cv2.warpPerspective(dep, H, (ri.CAM_W, ri.CAM_H), flags=cv2.INTER_NEAREST, borderValue=FAR)
        return np.ascontiguousarray(rgb), dep
