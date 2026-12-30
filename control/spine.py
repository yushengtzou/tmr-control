"""Franka Spine (vertical axis) client for the TMR UI. Pure standard library, no ROS.

Talks to the Spine API on the TMR base (https://172.16.16.10/spineapi/). Heights are millimetres above
the lowest position. Only the absolute, limit-respecting move (motion-mm:start) is used; the
increment-based move is never used because it ignores the user limits.
"""
import json
import ssl
import threading
import time
import urllib.error
import urllib.request

VEL_MIN, VEL_MAX = 5, 50        # mm/s allowed from the UI (the API suggests 10 slow .. 100 fast)
ACC = 100                       # mm/s^2, the API's recommended value
STEP_MAX = 100                  # mm, largest single relative step from the UI


class Spine:
    def __init__(self, base_url, poll_s=0.5, timeout=3.0):
        self.url = base_url.rstrip("/")
        self.timeout = timeout
        self.ctx = ssl.create_default_context()
        self.ctx.check_hostname = False
        self.ctx.verify_mode = ssl.CERT_NONE           # the TMR uses a self-signed certificate
        self.lock = threading.Lock()
        self.s = {"ok": False, "state": "?", "pos": None, "error": "", "lo": 0, "hi": 770,
                  "moving": False, "target": None, "stamp": 0.0}
        self._last_pos, self._last_change, self._cmd_t = None, 0.0, 0.0
        self.poll_s = poll_s
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- HTTP
    def _req(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self.ctx) as r:
                raw = r.read().decode(errors="replace")
                code = r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read().decode(errors="replace"), e.code
        except Exception as e:  # noqa: BLE001  (timeouts, connection refused, ...)
            return 0, f"{type(e).__name__}: {e}"
        try:
            return code, json.loads(raw) if raw.strip() else None
        except ValueError:
            return code, raw

    # ---- polling
    def _loop(self):
        n = 0
        while True:
            try:
                self._poll(full=(n % 10 == 0))
            except Exception:  # noqa: BLE001
                pass
            n += 1
            time.sleep(self.poll_s)

    def _poll(self, full=False):
        c1, st = self._req("GET", "/state")
        c2, pos = self._req("GET", "/position-mm")
        now = time.time()
        with self.lock:
            s = self.s
            s["ok"] = c1 == 200 and c2 == 200
            if c1 == 200:
                s["state"] = st if isinstance(st, str) else (st or {}).get("state", "?")
            if c2 == 200 and isinstance(pos, dict) and isinstance(pos.get("position"), (int, float)):
                p = pos["position"]
                if self._last_pos is None or abs(p - self._last_pos) >= 1:
                    self._last_pos, self._last_change = p, now
                s["pos"] = p
            s["stamp"] = now
            if s["target"] is not None and s["pos"] is not None:
                reached = abs(s["pos"] - s["target"]) <= 1
                stalled = now - max(self._last_change, self._cmd_t) > 2.0
                if reached or stalled or s["state"] != "SwitchedOn":
                    s["target"] = None
            s["moving"] = s["target"] is not None
        if full:
            c, e = self._req("GET", "/error")
            c3, prm = self._req("GET", "/parameters")
            with self.lock:
                if c == 200 and isinstance(e, dict):
                    self.s["error"] = "" if e.get("error_code") in (0, None) else f"{e.get('error_code')}: {e.get('description')}"
                if c3 == 200 and isinstance(prm, dict):
                    ul = prm.get("user_limits") or {}
                    self.s["lo"] = int(ul.get("lower_limit_in_mm", 0))
                    self.s["hi"] = int(ul.get("upper_limit_in_mm", 770))

    def snapshot(self):
        with self.lock:
            d = dict(self.s)
        d["age"] = round(time.time() - d.pop("stamp"), 1) if d["stamp"] else None
        return d

    # ---- commands (each returns (ok, message))
    @staticmethod
    def _explain(code, body):
        if code == 0:
            return f"連不到 Spine（{body}）"
        if code == 424:
            return f"Spine 未開啟或正在移動中（{body}）"
        if code == 422:
            return f"參數不合法（{body}）"
        return f"Spine 回應 {code}：{body}"

    def switch(self, on):
        code, body = self._req("POST", "/spine:switch-on" if on else "/spine:switch-off")
        return (True, "ok") if code == 200 else (False, self._explain(code, body))

    def fault_reset(self):
        code, body = self._req("POST", "/spine:fault-reset")
        return (True, "ok") if code == 200 else (False, self._explain(code, body))

    def move_to(self, mm, vel):
        s = self.snapshot()
        if not s["ok"] or s["pos"] is None:
            return False, "讀不到 Spine 狀態"
        if s["state"] != "SwitchedOn":
            return False, f"Spine 目前是 {s['state']}，先按「開啟」"
        try:
            mm, vel = int(round(float(mm))), int(round(float(vel)))
        except (TypeError, ValueError):
            return False, "高度和速度要是數字"
        if not s["lo"] <= mm <= s["hi"]:
            return False, f"高度要在 {s['lo']}–{s['hi']} mm 之間"
        vel = max(VEL_MIN, min(VEL_MAX, vel))
        code, body = self._req("POST", "/motion-mm:start", {"position": mm, "velocity": vel, "acceleration": ACC, "deceleration": ACC})
        if code != 200:
            return False, self._explain(code, body)
        with self.lock:
            self.s["target"] = mm
            self._cmd_t = time.time()
        return True, f"前往 {mm} mm"

    def step(self, delta, vel):
        s = self.snapshot()
        if s["pos"] is None:
            return False, "讀不到 Spine 高度"
        try:
            delta = int(round(float(delta)))
        except (TypeError, ValueError):
            return False, "bad step"
        if delta == 0 or abs(delta) > STEP_MAX:
            return False, f"單次最多 ±{STEP_MAX} mm"
        return self.move_to(max(s["lo"], min(s["hi"], int(round(s["pos"])) + delta)), vel)

    def stop(self):
        """Quick stop. The spine ends up SwitchedOff and has to be switched on again."""
        code, body = self._req("POST", "/motion:quick-stop")
        with self.lock:
            self.s["target"] = None
        return (True, "Spine 已急停（要再按「開啟」才能移動）") if code == 200 else (False, self._explain(code, body))

    def stop_if_moving(self):
        if self.snapshot()["target"] is not None:
            return self.stop()
        return True, "not moving"
