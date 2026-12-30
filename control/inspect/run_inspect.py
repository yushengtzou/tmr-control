#!/usr/bin/env python3
"""Inspect the server rack with the robot (or with the console's MuJoCo backend), front then rear.

    python3 control/inspect/run_inspect.py --start X Y YAW_DEG [--confirm] [--planner cuarms|baseline]

Before starting (console, http://<robot>:8080):
  - both arms in "hold" (保持) and at the stowed pose "收納"; Spine switched on; base wheels in Drive
  - the robot parked in front of the rack; --start is where it stands in the rack's map frame
    (rack origin at x 2.6 m, y 0, server fronts facing -x; the default 0 0 0 is 2.6 m in front, facing the rack)
  - the rack carries its two ArUco labels (front and rear), as in the simulation
  - a person at the emergency stop. --confirm asks before every motion; use it for the first runs.

What it does: rack_inspect.py's episode (stand in front, find the label, photograph every LED and connector row,
drive round to the rear, same there), through control/inspect/robot_rig.py. Writes a report (JSON) and the last
annotated image of each item row.

Simulation of the same path (no robot):
    TMR_SIM_SCENE=inspect TMR_SIM_VIEWER=0 control/run_sim.sh &
    .venv/bin/python control/inspect/run_inspect.py --prepare --check-sim
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from robot_rig import RobotError, RobotRig, ri, SIDES, STOW_TOL  # noqa: E402


def prepare(rig):
    """Simulation only: arms to hold, Spine on and to the driving height, arms to the stowed pose (a straight
    joint move from wherever they are, NOT collision checked)."""
    if not rig._state.get("mujoco"):
        raise RobotError("--prepare is for the simulation: on the robot, stow the arms from the console")
    rig.move_spine(ri.DRIVE_SPINE)
    rig.move_arms({s: np.array(ri.STOW[s]) for s in SIDES})


def inspect(rig, log):
    insp = ri.inspect_face_cu if rig.cu else ri.inspect_face
    rack_est = rig.rack_nominal_T()
    D, pose, _ = ri.choose_stand(rig, rack_est, "front")
    if D is None:
        raise RobotError("no stand in front of the rack from which every item can be reached")
    rig.phase = "drive to front"
    ri.approach(rig, ri.stand_pose(rack_est, "front", D + ri.UNLOCALISED_MARGIN, rig.layout), back=0.5, turn_first=True)
    rack_est = insp(rig, "front", rack_est, log, D)
    Dr, pose_r, _ = ri.choose_stand(rig, rack_est, "rear")
    if Dr is None:
        log["errors"].append("rear: no stand from which every item can be reached; rear not inspected")
        return
    rig.phase = "drive to rear"
    if log["localisation"].get("front") == "failed":
        ri.drive_around(rig, rack_est, ri.stand_pose(rack_est, "rear", Dr + ri.UNLOCALISED_MARGIN, rig.layout),
                        extra=ri.UNLOCALISED_MARGIN)
    else:
        ri.drive_around(rig, rack_est, pose_r)
    insp(rig, "rear", rack_est, log, Dr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--cam", default="http://127.0.0.1:8081")
    ap.add_argument("--start", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--planner", choices=("cuarms", "baseline"), default="cuarms")
    ap.add_argument("--confirm", action="store_true", help="ask before every motion")
    ap.add_argument("--prepare", action="store_true", help="simulation only: hold mode, Spine on, stow the arms")
    ap.add_argument("--check-sim", action="store_true", help="simulation only: compare with the injected defects")
    ap.add_argument("--out", default=os.path.join(HERE, "reports", time.strftime("%Y%m%d_%H%M%S")))
    a = ap.parse_args()
    t0 = time.time()
    if a.prepare:                        # the console starts with the arms off and the Spine off
        import urllib.request

        def post(path, body):
            req = urllib.request.Request(a.server + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=5).read())
        st = json.loads(urllib.request.urlopen(a.server + "/api/state", timeout=5).read())
        if not st.get("mujoco"):
            sys.exit("--prepare is for the simulation: on the robot, set hold mode and stow the arms from the console")
        for s in SIDES:
            post("/api/mode", {"arm": s, "mode": "hold"})
        post("/api/spine", {"action": "on"})
        time.sleep(1.0)
    rig = None
    log = {"items": {}, "localisation": {}, "errors": [], "cuarms": [], "planner": a.planner, "result": "not finished"}
    try:
        rig = RobotRig(a.server, a.cam, (a.start[0], a.start[1], np.radians(a.start[2])), confirm=a.confirm)
        if a.prepare:
            rig.phase = "prepare"
            prepare(rig)
        off = max(float(np.max(np.abs(rig.d.qpos[rig.qa[s]] - ri.STOW[s]))) for s in SIDES)
        if off > STOW_TOL:
            raise RobotError(f"the arms are not at the stowed pose (off by {off:.2f} rad): go to '收納' in the console first")
        if a.planner == "cuarms":
            rig.cu = ri.CuPlanner(rig)
        inspect(rig, log)
        log["result"] = "finished"
    except RobotError as e:
        log["result"] = f"stopped: {e}"
        log["errors"].append(f"{rig.phase if rig else 'start'}: {e}")
    except KeyboardInterrupt:
        log["result"] = "stopped by the operator (Ctrl-C)"
    except Exception as e:  # noqa: BLE001  (a bug or a planner failure: stop the robot, keep the report)
        import traceback
        log["result"] = f"stopped: {type(e).__name__}: {e}"
        log["errors"].append(traceback.format_exc(limit=6))
    finally:
        if rig is not None:
            rig.twist = np.zeros(3)
            rig.stop_all()
    log["wall_time_s"] = round(time.time() - t0, 1)
    items = log["items"]
    bad = {k: v["pred"] for k, v in items.items() if v["pred"] not in ("ok", "seated")}
    log["summary"] = {"items_reported": len(items), "not_ok": bad}
    if a.check_sim and rig is not None and rig._state.get("mujoco"):
        gt = rig._state["mujoco"]["inspect_gt"]["items"]
        log["sim_check"] = {"items": len(gt), "correct": sum(items.get(k, {}).get("pred") == v for k, v in gt.items()),
                            "injected": {k: v for k, v in gt.items() if v not in ("ok", "seated")},
                            "wrong": {k: (items.get(k, {}).get("pred"), v) for k, v in gt.items()
                                      if items.get(k, {}).get("pred") != v}}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump(log, fh, indent=1, default=str, ensure_ascii=False)
    if rig is not None:
        import cv2
        for s in SIDES:
            cv2.imwrite(os.path.join(a.out, f"last_view_{s}.jpg"), rig.last_view[s][:, :, ::-1])
    print(json.dumps({k: log[k] for k in ("result", "summary", "localisation", "errors", "wall_time_s") if k in log}
                     | ({"sim_check": log["sim_check"]} if "sim_check" in log else {}), indent=1, ensure_ascii=False, default=str))
    print(f"report: {os.path.join(a.out, 'report.json')}")
    sys.exit(0 if log["result"] == "finished" else 1)


if __name__ == "__main__":
    main()
