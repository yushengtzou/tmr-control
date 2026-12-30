#!/usr/bin/env python3
"""Lidar view for the TMR UI: the two SICK nanoScan3 scans as points in the base frame, over HTTP.

  http://<jetson>:8082/scan     JSON: points [x, y] in metres (x forward, y left), nearest obstacle, data age

Separate process from server.py on purpose (like camera.py): low priority, cannot stall the arm controls.
Display only. This is NOT a safety function and nothing here stops the robot.
The scanner drivers themselves are started by run_lidar.sh (Franka's franka_mobile_sensors launch).
"""
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan

PORT = int(os.environ.get("TMR_LIDAR_PORT", "8082"))
STEP = 3                      # keep every 3rd beam (0.5 deg) for the display
# Mounting poses in base_link, from franka_mobile_sensors/robots/tmrv0_2_with_sensors.urdf.xacro:
# both scanners are mounted upside-down (roll 180 deg) on opposite corners.
LIDARS = {"front": {"topic": "/lidar_front/scan", "xy": (0.328, 0.218), "yaw": math.radians(45)},
          "rear": {"topic": "/lidar_rear/scan", "xy": (-0.328, -0.218), "yaw": math.radians(-135)}}
# Approximate base outline (m), only for drawing and for the "nearest obstacle" number.
HALF_L, HALF_W = 0.42, 0.31
SELF_MARGIN = 0.03            # returns closer than this to the outline are the robot itself

latest = {}
lock = threading.Lock()


def to_base(msg, cfg):
    r = np.asarray(msg.ranges, dtype=np.float32)[::STEP]
    a = msg.angle_min + np.arange(len(msg.ranges), dtype=np.float32)[::STEP] * msg.angle_increment
    ok = np.isfinite(r) & (r > max(msg.range_min, 0.05)) & (r < msg.range_max)
    r, a = r[ok], a[ok]
    lx, ly = r * np.cos(a), -r * np.sin(a)          # roll 180 deg flips y
    c, s = math.cos(cfg["yaw"]), math.sin(cfg["yaw"])
    x = cfg["xy"][0] + c * lx - s * ly
    y = cfg["xy"][1] + s * lx + c * ly
    return x, y


def outline_distance(x, y):
    dx = np.maximum(np.abs(x) - HALF_L, 0.0)
    dy = np.maximum(np.abs(y) - HALF_W, 0.0)
    return np.hypot(dx, dy)


def make_cb(name):
    def cb(msg):
        with lock:
            latest[name] = (time.time(), msg)
    return cb


def snapshot():
    with lock:
        items = dict(latest)
    out = {"lidars": {}, "outline": [HALF_L, HALF_W], "nearest": None, "t": time.time()}
    best = None
    for name, cfg in LIDARS.items():
        if name not in items:
            out["lidars"][name] = {"ok": False, "age": None, "pts": []}
            continue
        stamp, msg = items[name]
        x, y = to_base(msg, cfg)
        d = outline_distance(x, y)
        keep = d > SELF_MARGIN
        x, y, d = x[keep], y[keep], d[keep]
        age = time.time() - stamp
        out["lidars"][name] = {"ok": age < 1.0, "age": round(age, 2), "n": int(x.size),
                               "pts": np.round(np.stack([x, y], 1).astype(np.float64), 2).tolist()}
        if age < 1.0 and d.size:
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                best = (float(d[i]), float(x[i]), float(y[i]), name)
    if best:
        out["nearest"] = {"dist": round(best[0], 2), "x": round(best[1], 2), "y": round(best[2], 2), "lidar": best[3]}
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.split("?")[0] != "/scan":
            self.send_response(404); self.end_headers(); return
        body = json.dumps(snapshot(), separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    rclpy.init()
    node = rclpy.create_node("tmr_ui_lidar")
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
    for name, cfg in LIDARS.items():
        node.create_subscription(LaserScan, cfg["topic"], make_cb(name), qos)
    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever, daemon=True).start()
    print(f"TMR lidar view on http://0.0.0.0:{PORT}/scan", flush=True)
    rclpy.spin(node)
