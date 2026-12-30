#!/usr/bin/env python3
"""MuJoCo model of the server cabinet in Collected_cabinet/ (Omniverse collect of the Inventec rack scene), for
the server-rack inspection task (sim/inspect/).

Input : Collected_cabinet/cabinet.usdc (one scanned cabinet mesh + three server references, no physics)
Output: sim/mjcf/assets/server_rack/*  (meshes, front-panel texture)   sim/mjcf/server_rack.json (item layout)
        sim/mjcf/inspect_scene.xml     (Mobile FR3 Duo from duo_scene.xml + this cabinet, no table/cube/cart)

Rack frame (as in the USD, shifted so z = 0 is the floor): x = width, y = depth with the server FRONT panels at
+y (y ~ 0.74) and their BACK panels at -y (y ~ 0.01), z up. The cabinet's only door is on the -y (rear) side,
hinged at x ~ +0.39 and modelled open (as in the USD, swung 90 degrees to -y).

What is converted and what is added:
- Cabinet: the 677k-triangle scan, decimated to ~DECIMATE_TRIS for drawing. It does not collide: collision is a
  set of boxes (side panels, top, plinth, open door) measured from the mesh.
- Servers (USD: server, server01, server_01): body and back panel drawn from the USD mesh, the front panel with
  the IMG_8974.jpg photo as texture (UVs from primvars:st). Each server is also a collision box.
  The two USD servers are 0.80 m wide and poke through the cabinet side panels by ~1 cm (asset as delivered).
- Added for inspection (not in the USD), positions in server_rack.json:
  * two status LEDs on each server front ("sys" at x +0.30, "psu" at x -0.30), 8 mm, emissive. Colour is set at
    run time through model.geom_rgba: green = OK, amber = fault, off = fault.
  * three plugs on the back panel of the two full-depth servers (power at x -0.30, two RJ45 at x +0.05/+0.08),
    each with a socket face and a cable routed down then sideways (so it does not hide other ports). Every
    plug has three variants (seated / loose = pulled 12 mm out / unplugged = hanging below); the run time shows
    one variant by moving the others to geom group HIDDEN_GROUP (rendering skips that group).

    .venv/bin/python sim/build_server_rack.py          # needs usd-core and fast-simplification (build only)
    .venv/bin/python -m mujoco.viewer --mjcf sim/mjcf/inspect_scene.xml
"""
import argparse
import json
import os
import shutil
import struct

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
USD = os.path.join(HERE, "assets", "Collected_cabinet", "cabinet.usdc")
TEXTURE = os.path.join(HERE, "assets", "Collected_cabinet", "server", "textures", "IMG_8974.jpg")
MJCF = os.path.join(HERE, "mjcf")
ASSETS = os.path.join(MJCF, "assets", "server_rack")
LAYOUT = os.path.join(MJCF, "server_rack.json")
DUO = os.path.join(MJCF, "duo_scene.xml")
SCENE = os.path.join(MJCF, "inspect_scene.xml")

DECIMATE_TRIS = 60000
Z_FLOOR = 1.03                 # USD cabinet mesh: feet at z = -1.03
HIDDEN_GROUP = 5               # geoms of the variants not shown (renderers disable this group)
RACK_POS = (2.6, 0.0)          # cabinet origin in the inspection scene (world, m)
RACK_YAW = np.pi / 2           # rack +y (server fronts) faces world -x, i.e. the robot at the origin
# collision bits as in build_mjcf.py: 1 world/objects, 2 left arm, 4 right arm, 8 chassis
CT_OBJECT = (1, 1 | 2 | 4 | 8)

SERVERS = {   # USD prim -> name in the layout
    "/root/server": "srv_low",
    "/root/server01": "srv_mid",
    "/root/server_01": "srv_top",
}
LED_X = {"sys": 0.30, "psu": -0.30}
LED_HALF = (0.004, 0.0015, 0.004)
PORTS = {     # name: (x, kind, plug half-size (x, depth, z), boot colour)
    "pwr": (-0.20, "power", (0.011, 0.0125, 0.008), (0.05, 0.05, 0.05, 1)),
    "eth0": (0.05, "rj45", (0.0075, 0.0125, 0.0065), (0.10, 0.35, 0.85, 1)),
    "eth1": (0.08, "rj45", (0.0075, 0.0125, 0.0065), (0.95, 0.80, 0.15, 1)),
}
MARKERS = {   # ArUco DICT_4X4_50 asset label on a blanking panel between srv_mid and srv_top, front and rear
    "front": {"id": 7, "face": "front"},
    "rear": {"id": 8, "face": "back"},
}
MARKER_SIZE = 0.070            # m, black square (the printed label has a white border of 1/8 of that each side)
BLANK_Z = (1.40, 1.50)         # blanking panel height span (m), x +-0.30
LOOSE_OUT = 0.012              # m, a loose plug sits this much further out than a seated one
CABLE_R = 0.0035

# collision boxes of the cabinet, rack frame (centre, half size), measured from the scan
CAB_BOXES = {
    "side_l": ((-0.408, 0.355, 1.03), (0.010, 0.475, 0.98)),
    "side_r": ((0.380, 0.355, 1.03), (0.010, 0.475, 0.98)),
    "top": ((-0.014, 0.355, 2.04), (0.404, 0.475, 0.02)),
    "plinth": ((-0.014, 0.355, 0.05), (0.404, 0.475, 0.05)),
    "door": ((0.400, -0.46, 1.04), (0.025, 0.34, 0.97)),
}
RGBA = {"steel": (0.62, 0.63, 0.65, 1), "back": (0.06, 0.06, 0.065, 1), "cab": (0.70, 0.71, 0.70, 1),
        "socket": (0.02, 0.02, 0.02, 1), "led_off": (0.12, 0.12, 0.10, 1)}
LED_RGBA = {"ok": (0.1, 1.0, 0.2, 1), "amber": (1.0, 0.55, 0.0, 1), "off": RGBA["led_off"]}


# ----------------------------------------------------------------------------------------- USD -> meshes
def _usd_meshes(path):
    from pxr import Usd, UsdGeom   # build-time only
    st = Usd.Stage.Open(path)
    xc = UsdGeom.XformCache()
    out = {}
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        M = np.array(xc.GetLocalToWorldTransform(p), float)
        pts = np.array(m.GetPointsAttr().Get(), float)
        pts = (np.c_[pts, np.ones(len(pts))] @ M)[:, :3] + [0, 0, Z_FLOOR]
        cnt = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get())
        start = np.r_[0, np.cumsum(cnt)[:-1]]
        st_pv = UsdGeom.PrimvarsAPI(m).GetPrimvar("st")
        uv = np.array(st_pv.Get(), float) if st_pv and st_pv.HasValue() else None
        subsets = {s.GetPrim().GetName(): np.array(s.GetIndicesAttr().Get())
                   for s in UsdGeom.Subset.GetAllGeomSubsets(m)}
        out[str(p.GetPath())] = dict(pts=pts, cnt=cnt, idx=idx, start=start, uv=uv, subsets=subsets)
    return out


def _tris(mesh, faces=None):
    """Fan-triangulate the given faces; returns (vertex triangles, face-vertex-corner triangles)."""
    faces = np.arange(len(mesh["cnt"])) if faces is None else faces
    tv, tc = [], []
    for f in faces:
        s, c = mesh["start"][f], mesh["cnt"][f]
        for j in range(1, c - 1):
            tv.append(mesh["idx"][[s, s + j, s + j + 1]])
            tc.append([s, s + j, s + j + 1])
    return np.array(tv, int), np.array(tc, int)


def _write_stl(fn, v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(fn, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, tri
        fh.write(rec.tobytes())


def _write_obj_uv(fn, mesh, faces):
    """Front panel with per-corner UVs (faceVarying st), unwelded so every corner keeps its own UV."""
    tv, tc = _tris(mesh, faces)
    with open(fn, "w") as fh:
        for k in range(len(tv)):
            for vi in tv[k]:
                fh.write("v %.6f %.6f %.6f\n" % tuple(mesh["pts"][vi]))
        for k in range(len(tv)):
            for ci in tc[k]:
                fh.write("vt %.6f %.6f\n" % tuple(mesh["uv"][ci]))
        for k in range(len(tv)):
            a = 3 * k + 1
            fh.write(f"f {a}/{a} {a + 1}/{a + 1} {a + 2}/{a + 2}\n")


def _ray_y(mesh, x, z, y0):
    """First hit of the ray (x, y0 -> +y, z) on the mesh (Moller-Trumbore); returns the hit y or None."""
    tv, _ = _tris(mesh)
    v0, v1, v2 = (mesh["pts"][tv[:, k]] for k in range(3))
    o, dvec = np.array([x, y0, z]), np.array([0.0, 1.0, 0.0])
    e1, e2 = v1 - v0, v2 - v0
    pv = np.cross(dvec, e2)
    det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    tv_ = o - v0
    u = (tv_ * pv).sum(1) * inv
    qv = np.cross(tv_, e1)
    w = (qv * dvec).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)
    return float(y0 + t[hit].min()) if hit.any() else None


def convert(usd=USD):
    import cv2
    import fast_simplification
    os.makedirs(ASSETS, exist_ok=True)
    meshes = _usd_meshes(usd)
    cab = meshes["/root/mesh/mesh"]
    tv, _ = _tris(cab)
    used = np.unique(tv)
    remap = -np.ones(len(cab["pts"]), int)
    remap[used] = np.arange(len(used))
    pts, faces = fast_simplification.simplify(cab["pts"][used].astype(np.float32), remap[tv].astype(np.int32),
                                              target_count=DECIMATE_TRIS)
    _write_stl(os.path.join(ASSETS, "cabinet.stl"), pts, faces)
    print(f"cabinet: {len(tv)} -> {len(faces)} triangles")
    layout = {"frame": "rack: x width, +y server fronts, z up from floor", "servers": {}, "leds": {}, "ports": {}}
    for prim, name in SERVERS.items():
        mesh = next(v for k, v in meshes.items() if k.startswith(prim + "/"))
        for sub, faces_ in mesh["subsets"].items():
            if sub == "front_panel":
                _write_obj_uv(os.path.join(ASSETS, f"{name}_front.obj"), mesh, faces_)
            else:
                _write_stl(os.path.join(ASSETS, f"{name}_{sub}.stl"), mesh["pts"], _tris(mesh, faces_)[0])
        lo, hi = mesh["pts"].min(0), mesh["pts"].max(0)
        front_y = mesh["pts"][np.unique(_tris(mesh, mesh["subsets"]["front_panel"])[0])][:, 1].max()
        layout["servers"][name] = {"lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(),
                                   "front_y": round(float(front_y), 4),
                                   "subsets": sorted(mesh["subsets"]), "has_back": "back_panel" in mesh["subsets"]}
        zc = (lo[2] + hi[2]) / 2
        for led, x in LED_X.items():
            layout["leds"][f"{name}.{led}"] = {"pos": [x, round(float(front_y) + LED_HALF[1], 4),
                                                       round(float(hi[2] - 0.022), 4)], "normal": [0, 1, 0]}
        if "back_panel" in mesh["subsets"]:
            for port, (x, kind, half, _) in PORTS.items():
                # the back panel is not flat (port cut-outs ~10 mm deep): seat each socket on the local surface
                surf = _ray_y(mesh, x, zc, float(lo[1]) - 0.1)
                layout["ports"][f"{name}.{port}"] = {"pos": [x, round(surf, 4), round(float(zc), 4)],
                                                     "normal": [0, -1, 0], "kind": kind, "half": list(half),
                                                     "server_bottom_z": round(float(lo[2]), 4)}
    # blanking panels + ArUco labels, front (+y, flush with server fronts) and rear (-y, flush with back panels)
    y_front = max(s["front_y"] for s in layout["servers"].values())
    y_back = min(s["lo"][1] for s in layout["servers"].values() if s["has_back"])
    zc, h = sum(BLANK_Z) / 2, MARKER_SIZE / 2
    layout["markers"] = {}
    for key, mk in MARKERS.items():
        front = mk["face"] == "front"
        y = y_front + 0.004 if front else y_back - 0.004
        right = np.array([-1.0, 0, 0]) if front else np.array([1.0, 0, 0])   # viewer's right, looking at the face
        up = np.array([0, 0, 1.0])
        c = np.array([0.0, y, zc])
        corners = [c - right * h + up * h, c + right * h + up * h, c + right * h - up * h, c - right * h - up * h]
        layout["markers"][key] = {"id": mk["id"], "center": c.round(4).tolist(), "normal": [0, 1 if front else -1, 0],
                                  "size": MARKER_SIZE, "corners_tl_tr_br_bl": [p.round(4).tolist() for p in corners],
                                  "panel_y": round(y + (-0.002 if front else 0.002), 4)}
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        im = cv2.aruco.generateImageMarker(dic, mk["id"], 192)
        im = cv2.copyMakeBorder(im, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(os.path.join(ASSETS, f"aruco_{key}.png"), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
        hb = h * 240 / 192                         # label half size incl. white border
        q = [c - right * hb + up * hb, c + right * hb + up * hb, c + right * hb - up * hb, c - right * hb - up * hb]
        uv = [(0, 1), (1, 1), (1, 0), (0, 0)]
        with open(os.path.join(ASSETS, f"aruco_{key}.obj"), "w") as fh:
            for p in q:
                fh.write("v %.5f %.5f %.5f\n" % tuple(p))
            for t in uv:
                fh.write("vt %.3f %.3f\n" % t)
            fh.write("f 1/1 3/3 2/2\nf 1/1 4/4 3/3\n" if front else "f 1/1 3/3 2/2\nf 1/1 4/4 3/3\n")
    img = cv2.imread(TEXTURE)
    cv2.imwrite(os.path.join(ASSETS, "server_front.png"), cv2.resize(img, (1024, 768), interpolation=cv2.INTER_AREA))
    with open(LAYOUT, "w") as fh:
        json.dump(layout, fh, indent=1)
    print(f"wrote {ASSETS}/ and {LAYOUT}")
    return layout


# ----------------------------------------------------------------------------------------- MjSpec
def _box(body, name, pos, half, rgba, collide=False, group=0):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba),
                      group=group)
    g.contype, g.conaffinity = (CT_OBJECT if collide else (0, 0))
    return g


def _capsule(body, name, a, b, rgba, group=0):
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(a) + list(b), size=[CABLE_R, 0, 0],
                      rgba=list(rgba), group=group)
    g.contype = g.conaffinity = 0
    return g


def add_server_rack(spec, parent, layout, name="srack", pos=(0, 0, 0), yaw=0.0, meshdir=ASSETS):
    """Cabinet + servers + LEDs + plugs, fixed to `parent`. Geom names: {name}_led_{server}.{led},
    {name}_plug_{server}.{port}_{seated|loose|unplugged}_* . Plugs start 'seated'."""
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    rack = parent.add_body(name=name, pos=list(pos), quat=q)
    rack.add_site(name=f"{name}_origin", size=[0.01, 0, 0], rgba=[0, 0, 0, 0])

    def mesh(mname, file, rgba, material=None):
        spec.add_mesh(name=f"{name}_{mname}", file=os.path.join(meshdir, file),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)   # open surfaces; the rack is static
        g = rack.add_geom(name=f"{name}_{mname}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_{mname}",
                          rgba=list(rgba))
        if material:
            g.material = material
        g.contype = g.conaffinity = 0
        return g

    mesh("cabinet", "cabinet.stl", RGBA["cab"])
    spec.add_texture(name=f"{name}_front", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     file=os.path.join(meshdir, "server_front.png"))
    mat = spec.add_material(name=f"{name}_front")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_front"
    for sname, s in layout["servers"].items():
        for sub in s["subsets"]:
            if sub == "front_panel":
                mesh(f"{sname}_front", f"{sname}_front.obj", (1, 1, 1, 1), material=f"{name}_front")
            else:
                mesh(f"{sname}_{sub}", f"{sname}_{sub}.stl", RGBA["back" if sub == "back_panel" else "steel"])
        lo, hi = np.array(s["lo"]), np.array(s["hi"])
        _box(rack, f"{name}_col_{sname}", (lo + hi) / 2, (hi - lo) / 2 - 0.002, (0, 0, 0, 0), collide=True)
    for bname, (c, h) in CAB_BOXES.items():
        _box(rack, f"{name}_col_{bname}", c, h, (0, 0, 0, 0), collide=True)
    for key, mk in layout["markers"].items():
        y = mk["panel_y"]
        _box(rack, f"{name}_blank_{key}", (0, y, sum(BLANK_Z) / 2), (0.30, 0.0015, (BLANK_Z[1] - BLANK_Z[0]) / 2),
             RGBA["back"], collide=True)
        spec.add_mesh(name=f"{name}_aruco_{key}", file=os.path.join(meshdir, f"aruco_{key}.obj"),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.add_texture(name=f"{name}_aruco_{key}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         file=os.path.join(meshdir, f"aruco_{key}.png"))
        mt = spec.add_material(name=f"{name}_aruco_{key}")
        mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_aruco_{key}"
        g = rack.add_geom(name=f"{name}_aruco_{key}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_aruco_{key}",
                          material=f"{name}_aruco_{key}")
        g.contype = g.conaffinity = 0
    spec.add_material(name=f"{name}_led", emission=0.9)     # LEDs glow; colour comes from geom rgba at run time
    for lname, led in layout["leds"].items():
        g = _box(rack, f"{name}_led_{lname}", led["pos"], LED_HALF, LED_RGBA["ok"])
        g.material = f"{name}_led"
    for pname, p in layout["ports"].items():
        x, y, z = p["pos"]
        hx, hd, hz = p["half"]
        boot = PORTS[pname.split(".")[1]][3]
        _box(rack, f"{name}_socket_{pname}", (x, y - 0.0008, z), (hx + 0.002, 0.0008, hz + 0.002), RGBA["socket"])
        z_run = p["server_bottom_z"] - 0.012
        for var, out in (("seated", 0.0), ("loose", LOOSE_OUT)):
            grp = 0 if var == "seated" else HIDDEN_GROUP
            yb = y - out - hd                      # plug body centre
            _box(rack, f"{name}_plug_{pname}_{var}_body", (x, yb, z), (hx, hd, hz), boot, group=grp)
            ye = yb - hd - 0.02
            _capsule(rack, f"{name}_plug_{pname}_{var}_c0", (x, yb - hd, z), (x, ye, z), RGBA["back"], group=grp)
            _capsule(rack, f"{name}_plug_{pname}_{var}_c1", (x, ye, z), (x, ye, z_run), RGBA["back"], group=grp)
            _capsule(rack, f"{name}_plug_{pname}_{var}_c2", (x, ye, z_run), (-0.40 if x < 0 else 0.40, ye, z_run),
                     RGBA["back"], group=grp)
        # unplugged: plug hangs on its cable below the server, socket empty
        yh, zh = y - 0.05, z_run - 0.06
        grp = HIDDEN_GROUP
        _box(rack, f"{name}_plug_{pname}_unplugged_body", (x, yh, zh), (hx, hz, hd), boot, group=grp)
        _capsule(rack, f"{name}_plug_{pname}_unplugged_c0", (x, yh, zh - hd), (x, yh, z_run - 0.12), RGBA["back"],
                 group=grp)
        _capsule(rack, f"{name}_plug_{pname}_unplugged_c1", (x, yh, z_run - 0.12),
                 (-0.40 if x < 0 else 0.40, yh, z_run - 0.12), RGBA["back"], group=grp)
    return rack


# ----------------------------------------------------------------------------------------- inspection scene
HAND_CAM = dict(pos=[0.065, 0.0, 0.02], quat=[0.0, 0.70710678, 0.70710678, 0.0], fovy=58.0)
# Assumed wrist camera (D405-like, 58 deg vertical FOV) on the +x side of each Franka Hand, looking along the
# approach axis (hand +z), image up = hand +x. The real robot has no wrist camera (cameras.json): this is a
# proposal to be checked against a real mount.


def build_scene(layout):
    spec = mujoco.MjSpec.from_file(DUO)
    spec.modelname = "fr3_duo_rack_inspect"
    spec.meshdir = os.path.join(MJCF, "assets")
    for b in ("table", "cube", "rack"):
        spec.delete(spec.body(b))
    for s in ("left", "right"):
        spec.body(f"{s}_fr3v2_hand").add_camera(name=f"cam_{s}_wrist", **HAND_CAM)
    add_server_rack(spec, spec.worldbody, layout, pos=(RACK_POS[0], RACK_POS[1], 0.0), yaw=RACK_YAW)
    w = spec.worldbody
    w.add_camera(name="overview", pos=[0.6, -2.6, 2.4], xyaxes=[0.78, 0.62, 0, -0.30, 0.38, 0.87], fovy=55)
    w.add_light(name="rack_light", pos=[1.2, 0.0, 3.0], dir=[0.5, 0, -1], diffuse=[0.5, 0.5, 0.5], castshadow=False)
    w.add_light(name="rack_light_rear", pos=[4.2, 0.0, 3.0], dir=[-0.5, 0, -1], diffuse=[0.5, 0.5, 0.5],
                castshadow=False)
    for k in list(spec.keys):
        spec.delete(k)
    model = spec.compile()
    ref = mujoco.MjModel.from_xml_path(DUO)
    d_ref = mujoco.MjData(ref)
    mujoco.mj_resetDataKeyframe(ref, d_ref, ref.key("home").id)
    qpos = np.zeros(model.nq)
    for j in range(model.njnt):
        n = model.joint(j).name
        try:
            jr = ref.joint(n)
        except KeyError:
            continue
        a, b = model.jnt_qposadr[j], ref.jnt_qposadr[jr.id]
        size = {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)
        qpos[a:a + size] = d_ref.qpos[b:b + size]
    spec.add_key(name="home", qpos=qpos.tolist())
    spec.compile()
    xml = spec.to_xml().replace(f'meshdir="{os.path.join(MJCF, "assets")}"', 'meshdir="assets"')
    for png in ("server_front.png", "aruco_front.png", "aruco_rear.png"):     # textures: no texturedir in the model
        xml = xml.replace(f'file="{ASSETS}/{png}"', f'file="assets/server_rack/{png}"')
    xml = xml.replace(f'{ASSETS}/', 'server_rack/')
    with open(SCENE, "w") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_path(SCENE)
    print(f"wrote {SCENE}: nq={m.nq} ngeom={m.ngeom} nmesh={m.nmesh}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", default=USD)
    ap.add_argument("--skip-convert", action="store_true", help="reuse assets/server_rack and server_rack.json")
    a = ap.parse_args()
    if a.skip_convert:
        with open(LAYOUT) as fh:
            layout = json.load(fh)
    else:
        layout = convert(a.usd)
    build_scene(layout)


if __name__ == "__main__":
    main()
