#!/usr/bin/env python3
"""Drive the Mobile FR3 Duo from quest_teleop's relay (Quest -> anvil OpenArm -> relay IK) through this console.

    relay  GET /get_joint, /get_end_pose  (robot mobile-fr3-duo: hand_tcp poses in base_link, gripper fingers)
      -> this bridge (30 Hz)
      -> server.py  POST /api/servo {pair: true}  (flange target; IK, speed, joint-limit and arm-gap limits there)
                    POST /api/gripper {width}       (simulation only)

An arm follows only while its OpenArm hand is being commanded (the relay reports its gripper with
source "command", i.e. the Quest grip is held). Otherwise the bridge stops sending and server.py's deadman
(0.25 s) holds the arm where it is. The same happens if the relay or this bridge stops.

The relay computes its poses with the Spine at SPINE_REF_M; the target is shifted by the console's measured
Spine height so the pose relative to the shoulders stays the same.

Stdlib only. Usage (relay and console on this PC):
    python3 quest_relay_bridge.py [--relay http://localhost:9600] [--ui http://localhost:8080]
"""
import argparse
import json
import math
import time
import urllib.error
import urllib.request

ROBOT = "mobile-fr3-duo"
SIDES = ("left", "right")
SPINE_REF_M = 0.30                       # rest_pose spine height in quest_teleop/robots/mobile-fr3-duo/robot.yaml
TCP_Z = 0.1034                           # flange -> hand_tcp: +0.1034 m along z, then -45 deg about z
TCP_YAW = -math.pi / 4
GRIP_STEP = 0.002                        # m of width change before a new gripper command is sent


def http(url, body=None, timeout=1.0):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={} if body is None else {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qrot(q, v):
    x, y, z, _ = qmul(qmul(q, (*v, 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return x, y, z


# flange = tcp * inv(flange->tcp): rotate back by -TCP_YAW about z, then step -TCP_Z along the flange z axis.
Q_TCP_TO_FLANGE = (0.0, 0.0, math.sin(-TCP_YAW / 2), math.cos(-TCP_YAW / 2))


def tcp_to_flange(position, orientation):
    q_tcp = tuple(orientation[k] for k in "xyzw")
    q_flange = qmul(q_tcp, Q_TCP_TO_FLANGE)
    dz = qrot(q_flange, (0.0, 0.0, -TCP_Z))
    return [position[k] + d for k, d in zip("xyz", dz)], list(q_flange)


class Bridge:
    def __init__(self, args):
        self.a = args
        self.spine = None                # m, measured; None until the console reports it
        self.spine_t = 0.0
        self.width = {s: None for s in SIDES}
        self.engaged = {s: False for s in SIDES}
        self.last_err = {}

    def log_once(self, key, msg):
        """Print a message when it changes, so a 30 Hz loop does not flood the terminal."""
        if self.last_err.get(key) != msg:
            self.last_err[key] = msg
            if msg:
                print(f"[{key}] {msg}", flush=True)

    def check_robot(self):
        robot = http(self.a.relay + "/get_robot")
        if robot == ROBOT:
            return
        if not self.a.set_robot:
            raise SystemExit(f"relay 目前的機器人是 {robot!r}，不是 {ROBOT!r}。加 --set-robot 讓 bridge 切換"
                             "（會改到所有 relay 使用者看到的機器人）。")
        http(self.a.relay + "/set_robot", {"robot": ROBOT})
        print(f"relay 機器人已切換成 {ROBOT}", flush=True)

    def update_spine(self):
        if time.time() - self.spine_t < 0.5:
            return
        self.spine_t = time.time()
        sp = http(self.a.ui + "/api/state", timeout=2.0)["spine"]
        self.spine = sp["pos"] / 1000.0 if sp.get("ok") and sp.get("pos") is not None else None

    def step(self):
        joints = {j["name"]: j for j in http(self.a.relay + "/get_joint")["joints"]}
        poses = {p["name"]: p for p in http(self.a.relay + "/get_end_pose")["end_poses"]}
        self.update_spine()
        if self.spine is None:
            self.log_once("spine", "主控台沒有回報 Spine 高度，暫停")
            return
        self.log_once("spine", "")
        for s in SIDES:
            finger = joints.get(f"{s}_fr3v2_1_finger_joint1")
            pose = poses.get(f"{s}_hand")
            engaged = (finger is not None and finger["source"] == "command" and pose is not None
                       and pose["valid"] and pose["position"] is not None)
            if engaged != self.engaged[s]:
                self.engaged[s] = engaged
                print(f"{s}: {'跟隨' if engaged else '停住（OpenArm 沒在操作）'}", flush=True)
            if not engaged:
                continue                 # stop sending: the console's deadman holds the arm
            pos, quat = tcp_to_flange(pose["position"], pose["orientation"])
            pos[2] += self.spine - SPINE_REF_M
            r = http(self.a.ui + "/api/servo", {"arm": s, "pos": pos, "quat": quat, "lin": self.a.lin,
                                                "ang": self.a.ang, "pair": True})
            self.log_once(f"{s} servo", "" if r["ok"] else r["msg"])
            width = 2.0 * finger["position"]
            if self.width[s] is None or abs(width - self.width[s]) >= GRIP_STEP:
                r = http(self.a.ui + "/api/gripper", {"arm": s, "width": width})
                self.width[s] = width
                self.log_once(f"{s} gripper", "" if r["ok"] else r["msg"])

    def run(self):
        while True:                      # the relay may still be starting: wait for it
            try:
                self.check_robot()
                break
            except (urllib.error.URLError, OSError, ValueError) as e:
                self.log_once("連線", f"等待 relay {self.a.relay}：{type(e).__name__}: {e}")
                time.sleep(1.0)
        self.log_once("連線", "")
        print(f"bridge: {self.a.relay} -> {self.a.ui}，{self.a.hz:g} Hz。Ctrl-C 停止。", flush=True)
        period = 1.0 / self.a.hz
        t_next = time.time()
        try:
            while True:
                try:
                    self.step()
                    self.log_once("連線", "")
                except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                    self.log_once("連線", f"{type(e).__name__}: {e}")
                t_next += period
                time.sleep(max(0.0, t_next - time.time()))
                if time.time() - t_next > 1.0:   # fell far behind (e.g. a timeout): do not burst to catch up
                    t_next = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            try:
                http(self.a.ui + "/api/stop", {})
                print("已送出停止", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"停止指令送不出去：{e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--relay", default="http://localhost:9600", help="quest_teleop relay")
    ap.add_argument("--ui", default="http://localhost:8080", help="this console (server.py)")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--lin", type=float, default=0.10, help="m/s flange speed (server.py caps it at CART_LIN_MAX)")
    ap.add_argument("--ang", type=float, default=0.50, help="rad/s flange rotation (capped at CART_ANG_MAX)")
    ap.add_argument("--set-robot", action="store_true", help=f"switch the relay to {ROBOT} if it is on another robot")
    a = ap.parse_args()
    a.relay, a.ui = a.relay.rstrip("/"), a.ui.rstrip("/")
    Bridge(a).run()


if __name__ == "__main__":
    main()
