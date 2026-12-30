#!/usr/bin/env python3
"""Camera streams for the TMR UI: RealSense colour images as MJPEG over HTTP.

  http://<jetson>:8081/status               JSON: every camera found and its state
  http://<jetson>:8081/stream/<id>.mjpg     live stream (multipart JPEG)
  http://<jetson>:8081/snapshot/<id>.jpg    one frame
  http://<jetson>:8081/stream/<id>.depth.mjpg   depth image, colourised (and /snapshot/<id>.depth.jpg)
  http://<jetson>:8081/stream.mjpg          same as /stream/ego.mjpg
  http://<jetson>:8081/rgbd/<id>.npz        one colour + raw depth pair (numpy .npz), for the rack inspection

Camera ids and labels come from cameras.json next to this file (matched by USB serial number, or by
model for cameras without one); cameras not listed there appear under an id made from their serial.

Deliberately separate from server.py (the arm UI): its own process, started with low CPU priority,
so the cameras can never stall or crash the arm controls. A camera is only opened while somebody is
watching it and is released a few seconds after the last viewer leaves.
Run with `python3 -s` (the system NumPy; OpenCV does not load with the user-site NumPy 2).
"""
import glob
import json
import math
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("TMR_CAM_PORT", "8081"))
QUALITY = int(os.environ.get("TMR_CAM_QUALITY", "70"))
DEFAULT_MODE = os.environ.get("TMR_CAM_MODE", "640x480x15")
IDLE_S = 5.0
DEPTH_NEAR_MM, DEPTH_FAR_MM = 200, 4000      # colour scale of the depth view: near = red, far = blue, no data = black


def load_config():
    try:
        return json.load(open(os.path.join(HERE, "cameras.json")))
    except (OSError, ValueError):
        return {}


def discover():
    """All RealSense colour sensors: [{usb, product, serial, usb_mbps, dev}]. A colour node offers YUYV
    and no depth (Z16) format. /dev/video numbers change between boots, so this is looked up each time."""
    out = {}
    for sysd in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        try:
            if open(os.path.join(sysd, "index")).read().strip() != "0":
                continue
            usb = os.path.realpath(os.path.join(sysd, "device", ".."))
            product = open(os.path.join(usb, "product")).read().strip()
            if "RealSense" not in product:
                continue
            dev = "/dev/" + os.path.basename(sysd)
            fm = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5).stdout
            kind = "depth_dev" if "Z16" in fm else ("dev" if "'YUYV'" in fm else None)
            if kind is None:
                continue
            if usb not in out:
                try:
                    serial = open(os.path.join(usb, "serial")).read().strip()
                except OSError:
                    serial = ""
                out[usb] = {"usb": os.path.basename(usb), "product": product, "serial": serial,
                            "usb_mbps": open(os.path.join(usb, "speed")).read().strip(), "dev": None, "depth_dev": None}
            if out[usb][kind] is None:
                out[usb][kind] = dev
        except (OSError, subprocess.SubprocessError):
            continue
    return list(out.values())


def identify(found, cfg):
    """Attach id/label/mode to each discovered camera."""
    res = {}
    for d in found:
        model = d["product"].split()[-1]                      # "435", "455"
        cid, entry = None, {}
        for k, e in cfg.items():
            if (e.get("serial") and e["serial"] == d["serial"]) or (not e.get("serial") and e.get("model") == model and not d["serial"]):
                cid, entry = k, e
                break
        if cid is None:
            cid = f"d{model}_{d['serial'][-4:]}" if d["serial"] else f"d{model}"
        res[cid] = {**d, "id": cid, "label": entry.get("label", cid), "mode": entry.get("mode", DEFAULT_MODE),
                    "depth_mode": entry.get("depth_mode", DEFAULT_MODE),
                    "order": entry.get("order", 99), "rotate": int(entry.get("rotate", 0)),
                    "depth_K": entry.get("depth_K"), "pose": entry.get("pose")}
    return res


class Camera:
    def __init__(self, cid):
        self.depth = cid.endswith(".depth")
        self.key = cid
        cid = cid[:-6] if self.depth else cid
        self.id = cid
        self.cond = threading.Condition()
        self.jpeg = None
        self.raw = None                # colour cameras: latest frame (BGR, sensor orientation) for /rgbd
        self.z_raw = None              # depth cameras: latest raw frame (mm, sensor orientation) for the 3D view
        self.z_cfg = None
        self.seq = 0
        self.viewers = 0
        self.last_view = 0.0
        self.info = {"state": "idle", "fps": 0.0, "error": ""}
        threading.Thread(target=self._run, daemon=True).start()

    def want(self):
        return self.viewers > 0 or time.time() - self.last_view < IDLE_S

    def _run(self):
        while True:
            if not self.want():
                time.sleep(0.2)
                continue
            d = identify(discover(), load_config()).get(self.id)
            if d is None:
                self.info.update(state="no camera", error="找不到這台相機")
                time.sleep(2.0)
                continue
            rot = None
            if self.depth:
                self._run_depth(d)
                continue
            if not d["dev"]:
                self.info.update(state="error", error="找不到彩色影像節點")
                time.sleep(2.0)
                continue
            w, h, fps = (int(x) for x in d["mode"].split("x"))
            rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(d["rotate"])
            cap = cv2.VideoCapture(d["dev"], cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.info.update(state="error", error="無法開啟相機（被其他程式佔用？）")
                time.sleep(2.0)
                continue
            for _ in range(10):            # let auto-exposure / white balance settle before the first frame goes out
                cap.read()
            self.info.update(state="streaming", error="")
            t0, n, fails = time.time(), 0, 0
            while self.want():
                ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails > 20:
                        self.info.update(state="error", error="讀不到影像")
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                self.raw = frame
                if rot is not None:
                    frame = cv2.rotate(frame, rot)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
                if ok:
                    with self.cond:
                        self.jpeg = buf.tobytes()
                        self.seq += 1
                        self.cond.notify_all()
                n += 1
                if time.time() - t0 >= 2.0:
                    self.info["fps"] = round(n / (time.time() - t0), 1)
                    t0, n = time.time(), 0
            cap.release()
            self.raw = None
            if self.info["state"] == "streaming":
                self.info.update(state="idle", fps=0.0)
            with self.cond:
                self.jpeg = None

    def _publish(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.seq += 1
                self.cond.notify_all()

    def _run_depth(self, d):
        """Depth (Z16, millimetres) read as raw frames from v4l2-ctl, colourised with a fixed distance scale."""
        if not d["depth_dev"]:
            self.info.update(state="error", error="找不到深度節點")
            time.sleep(2.0)
            return
        w, h, fps = (int(x) for x in d["depth_mode"].split("x"))
        rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(d["rotate"])
        # Two calls on purpose: the setting call prints text on stdout, which would shift the raw frames by an
        # odd number of bytes if it shared the pipe with the stream.
        subprocess.run(["v4l2-ctl", "-d", d["depth_dev"], f"--set-fmt-video=width={w},height={h},pixelformat=Z16 ",
                        f"--set-parm={fps}"], capture_output=True, timeout=5)
        proc = subprocess.Popen(["v4l2-ctl", "-d", d["depth_dev"], "--stream-mmap=4", "--stream-to=-"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        size = w * h * 2
        t0, n = time.time(), 0
        try:
            while self.want():
                buf = b""
                while len(buf) < size:
                    chunk = proc.stdout.read(size - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                if len(buf) < size:
                    self.info.update(state="error", error="讀不到深度影像（被其他程式佔用？）")
                    time.sleep(2.0)
                    break
                z = np.frombuffer(buf, np.uint16).reshape(h, w)
                self.z_raw, self.z_cfg = z, d
                if rot is not None:
                    z = cv2.rotate(z, rot)
                valid = z > 0
                g = np.clip((z.astype(np.float32) - DEPTH_NEAR_MM) / (DEPTH_FAR_MM - DEPTH_NEAR_MM), 0, 1)
                img = cv2.applyColorMap((255 - g * 255).astype(np.uint8), cv2.COLORMAP_JET)
                img[~valid] = 0
                zh, zw = z.shape
                patch = z[zh // 2 - 10:zh // 2 + 10, zw // 2 - 10:zw // 2 + 10]
                pv = patch[patch > 0]
                centre = float(np.median(pv)) / 1000 if pv.size > 40 else None
                cv2.drawMarker(img, (zw // 2, zh // 2), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
                cv2.putText(img, f"{centre:.2f} m" if centre else "-- m", (zw // 2 + 12, zh // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                self.info.update(state="streaming", error="", centre_m=centre, valid_pct=round(100 * float(valid.mean())))
                self._publish(img)
                n += 1
                if time.time() - t0 >= 2.0:
                    self.info["fps"] = round(n / (time.time() - t0), 1)
                    t0, n = time.time(), 0
        finally:
            proc.kill()
            proc.wait()
        self.z_raw = None
        if self.info["state"] == "streaming":
            self.info.update(state="idle", fps=0.0)
        with self.cond:
            self.jpeg = None

    def frame(self, last_seq, timeout=3.0):
        with self.cond:
            if self.seq == last_seq or self.jpeg is None:
                self.cond.wait(timeout)
            return (self.seq, self.jpeg) if self.seq != last_seq else (last_seq, None)


CAMS = {}
CAMS_LOCK = threading.Lock()


def get_cam(cid):
    with CAMS_LOCK:
        if cid not in CAMS:
            CAMS[cid] = Camera(cid)
        return CAMS[cid]


def status():
    known = identify(discover(), load_config())
    cams = []
    for cid, d in sorted(known.items(), key=lambda kv: (kv[1]["order"], kv[0])):
        c = CAMS.get(cid)
        dc = CAMS.get(cid + ".depth")
        cams.append({"id": cid, "label": d["label"], "product": d["product"], "serial": d["serial"], "mode": d["mode"], "rotate": d["rotate"],
                     "usb_mbps": d["usb_mbps"], "viewers": c.viewers if c else 0, "has_depth": bool(d["depth_dev"]), "depth_mode": d["depth_mode"],
                     "depth": {**dc.info, "viewers": dc.viewers} if dc else {"state": "idle", "fps": 0.0, "error": "", "viewers": 0},
                     **(c.info if c else {"state": "idle", "fps": 0.0, "error": ""})})
    return {"cameras": cams}


def cloud(step=8, max_m=6.0):
    """Depth of every camera that has a mounting pose in cameras.json, as points in the robot base frame
    (x forward, y left, z up, metres). Asking for it keeps those depth streams open."""
    cfg = load_config()
    out = {"cameras": {}, "t": time.time()}
    for cid, entry in cfg.items():
        if not entry.get("pose") or not entry.get("depth_K"):
            continue
        cam = get_cam(cid + ".depth")
        cam.last_view = time.time()
        z = cam.z_raw
        if z is None:
            out["cameras"][cid] = {"ok": False, "pts": []}
            continue
        fx, fy, cx, cy = entry["depth_K"]
        h, w = z.shape
        v, u = np.mgrid[step // 2:h:step, step // 2:w:step]
        zz = z[v, u].astype(np.float32) / 1000.0
        ok = (zz > 0.15) & (zz < max_m)
        zz, u, v = zz[ok], u[ok], v[ok]
        xo, yo = (u - cx) * zz / fx, (v - cy) * zz / fy
        link = np.stack([zz, -xo, -yo], 1)                    # optical (z fwd, x right, y down) -> link (x fwd, y left, z up)
        r, p, y = (math.radians(a) for a in entry["pose"]["rpy_deg"])
        Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
        Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        base = link @ (Rz @ Ry @ Rx).T + np.array(entry["pose"]["xyz"])
        base = base[(base[:, 2] > -0.3) & (base[:, 2] < 2.5)]
        out["cameras"][cid] = {"ok": True, "n": int(len(base)), "pts": np.round(base.astype(np.float64), 2).tolist()}
    return out


def rgbd(cid, timeout=8.0):
    """One colour + raw depth pair of a camera for the rack inspection: .npz bytes with rgb (uint8, H x W x 3, sensor
    orientation), depth_mm (uint16, 0 = no data), K (fx, fy, cx, cy from cameras.json "depth_K") and t.
    The two images are taken as they are, not registered to each other: right for a D405, whose colour image comes
    from the depth sensor itself; NOT right for a D435/D455, whose colour sensor sits beside the depth sensors.
    The depth unit is taken as 1 mm (D405 default is 0.1 mm: set its depth unit to 0.001 in the camera, or change
    "depth_scale_mm" in cameras.json). None if the camera does not deliver both within the timeout."""
    import io
    cfg = load_config().get(cid) or {}
    if not cfg.get("depth_K"):
        return None
    c, dc = get_cam(cid), get_cam(cid + ".depth")
    s0, d0 = c.seq, dc.seq
    t_end = time.time() + timeout
    while time.time() < t_end:
        c.last_view = dc.last_view = time.time()
        if c.seq > s0 + 1 and dc.seq > d0 + 1 and c.raw is not None and dc.z_raw is not None:      # frames taken after the request
            z = dc.z_raw
            scale = float(cfg.get("depth_scale_mm", 1.0))
            if scale != 1.0:
                z = np.clip(z.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
            buf = io.BytesIO()
            np.savez_compressed(buf, rgb=c.raw[:, :, ::-1], depth_mm=z, K=np.array(cfg["depth_K"], float), t=time.time())
            return buf.getvalue()
        time.sleep(0.02)
    return None


class H_(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/stream.mjpg":
            p = "/stream/ego.mjpg"
        if p == "/status":
            body = json.dumps(status(), ensure_ascii=False).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self._cors()
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif p == "/cloud":
            body = json.dumps(cloud(), separators=(",", ":")).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self._cors()
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif p.startswith("/rgbd/") and p.endswith(".npz"):
            body = rgbd(p[len("/rgbd/"):-4])
            if body is None:
                self.send_response(503); self._cors(); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "application/octet-stream"); self._cors()
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif p.startswith("/snapshot/") and p.endswith(".jpg"):
            cam = get_cam(p[len("/snapshot/"):-4])
            cam.last_view = time.time()
            jpg = None
            for _ in range(3):
                _, jpg = cam.frame(-1, 4.0)
                if jpg is not None:
                    break
            if jpg is None:
                self.send_response(503); self._cors(); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self._cors()
            self.send_header("Content-Length", str(len(jpg))); self.end_headers(); self.wfile.write(jpg)
        elif p.startswith("/stream/") and p.endswith(".mjpg"):
            cam = get_cam(p[len("/stream/"):-5])
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self._cors(); self.end_headers()
            cam.viewers += 1
            try:
                seq = -1
                while True:
                    seq, jpg = cam.frame(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                cam.viewers -= 1
                cam.last_view = time.time()
        else:
            self.send_response(404); self.end_headers()


if __name__ == "__main__":
    print(f"TMR cameras on http://0.0.0.0:{PORT}/status", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H_).serve_forever()
