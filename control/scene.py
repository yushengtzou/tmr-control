"""Robot scene for the 3D view: where every body of the Mobile FR3 Duo is, and an estimate of the external
load on each arm.

Geometry: the collision shapes of the URDF (small STL files), placed by forward kinematics from the measured
joint angles and the Spine height.

Load estimate (display only): tau_ext = tau_measured - gravity_model(q). It is what the joint torque sensors
see beyond the weight of the arm itself, so it contains: contact forces, the weight of any tool that is not
in the URDF, friction/acceleration while moving, and model error. The flange force is the least-squares
force/torque at the flange that explains tau_ext. This is our own estimate, not Franka's.
"""
import os

import numpy as np
import pinocchio as pin

JOINTS = [f"fr3v2_joint{i}" for i in range(1, 8)]
SPINE_JOINT = "franka_spine_vertical_joint"
# Rho-FR3-Duo convention, inferred from the checkpoint's stats.json and checked by forward kinematics
# (x/y agree within 1 cm): end-effector = arm flange (link8), expressed in the Duo mount frame, with the
# z origin 0.653 m below the mount origin; left arm first, then right; quaternion xyzw; gripper in [0, 1].
RHO_FRAME = "fr3_duo_mount_origin"
RHO_Z0 = 0.653
RHO_ORDER = ("left", "right")


class Scene:
    def __init__(self, urdf_path, package_dirs):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.geom = pin.buildGeomFromUrdf(self.model, urdf_path, pin.GeometryType.COLLISION, package_dirs=package_dirs)
        self.gdata = pin.GeometryData(self.geom)
        self.q = pin.neutral(self.model)
        self.idq, self.idv, self.jid, self.fid = {}, {}, {}, {}
        for side in ("left", "right"):
            ids = [self.model.getJointId(f"{side}_{j}") for j in JOINTS]
            self.jid[side] = ids
            self.idq[side] = [self.model.joints[i].idx_q for i in ids]
            self.idv[side] = [self.model.joints[i].idx_v for i in ids]
            self.fid[side] = self.model.getFrameId(f"{side}_fr3v2_link8")
        sj = self.model.getJointId(SPINE_JOINT)
        self.spine_q = self.model.joints[sj].idx_q if sj < self.model.njoints else None
        self.objects = []
        for i, go in enumerate(self.geom.geometryObjects):
            g = go.geometry
            kind = type(g).__name__
            o = {"i": i, "name": go.name, "parent": self.model.names[go.parentJoint]}
            if go.meshPath and os.path.isfile(go.meshPath):
                o.update(kind="mesh", path=go.meshPath, scale=[float(s) for s in go.meshScale])
            elif kind == "Box":
                o.update(kind="box", size=[float(2 * s) for s in g.halfSide])
            elif kind == "Cylinder":
                o.update(kind="cylinder", radius=float(g.radius), length=float(2 * g.halfLength))
            elif kind == "Sphere":
                o.update(kind="sphere", radius=float(g.radius))
            elif kind == "Capsule":
                o.update(kind="cylinder", radius=float(g.radius), length=float(2 * g.halfLength))
            else:
                o.update(kind="skip")
            self.objects.append(o)

    def _fk(self, q_by_side, spine_m):
        q = self.q.copy()
        if self.spine_q is not None and spine_m is not None:
            q[self.spine_q] = spine_m
        for side, q7 in q_by_side.items():
            if q7 is not None:
                q[self.idq[side]] = q7
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.model.getFrameId(RHO_FRAME)]

    def rho_state(self, q_by_side, spine_m, gripper=1.0):
        """(16,) state in Rho's convention, or None if an arm has no data."""
        if any(q_by_side.get(s) is None for s in RHO_ORDER):
            return None
        M = self._fk(q_by_side, spine_m)
        out = []
        for side in RHO_ORDER:
            T = M.inverse() * self.data.oMf[self.fid[side]]
            qt = pin.Quaternion(T.rotation)
            p = T.translation + np.array([0, 0, RHO_Z0])
            out += [*p, qt.x, qt.y, qt.z, qt.w, gripper]
        return [round(float(v), 5) for v in out]

    def rho_to_base(self, actions, q_by_side, spine_m):
        """Rho action chunk (N x 16) -> flange positions in the robot base frame, per arm."""
        M = self._fk(q_by_side, spine_m)
        a = np.asarray(actions, float).reshape(-1, 16)
        res = {}
        for k, side in enumerate(RHO_ORDER):
            p = a[:, 8 * k:8 * k + 3] - np.array([0, 0, RHO_Z0])
            res[side] = np.round(p @ M.rotation.T + M.translation, 4).tolist()
        return res

    def describe(self):
        return [{k: v for k, v in o.items() if k != "path"} for o in self.objects if o["kind"] != "skip"]

    def mesh_path(self, i):
        o = self.objects[i] if 0 <= i < len(self.objects) else None
        return o["path"] if o and o["kind"] == "mesh" else None

    def update(self, q_by_side, tau_by_side, spine_m):
        """-> {"poses": {i: [x,y,z,qx,qy,qz,qw]}, "arms": {side: {...load estimate...}}}"""
        q = self.q.copy()
        if self.spine_q is not None and spine_m is not None:
            q[self.spine_q] = spine_m
        for side, q7 in q_by_side.items():
            if q7 is not None:
                q[self.idq[side]] = q7
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata)
        poses = {}
        for o in self.objects:
            if o["kind"] == "skip":
                continue
            T = self.gdata.oMg[o["i"]]
            qt = pin.Quaternion(T.rotation)
            poses[o["i"]] = [round(float(v), 4) for v in (*T.translation, qt.x, qt.y, qt.z, qt.w)]
        arms = {}
        g = pin.computeGeneralizedGravity(self.model, self.data, q)
        pin.computeJointJacobians(self.model, self.data, q)
        for side, tau in tau_by_side.items():
            if tau is None or q_by_side.get(side) is None:
                continue
            tau_ext = np.asarray(tau, float) - g[self.idv[side]]
            J = pin.getFrameJacobian(self.model, self.data, self.fid[side], pin.LOCAL_WORLD_ALIGNED)[:, self.idv[side]]
            # wrench at the flange that best explains tau_ext:  tau_ext = J^T w   (damped least squares)
            JT = J.T
            w = np.linalg.solve(JT.T @ JT + 1e-4 * np.eye(6), JT.T @ tau_ext)
            joints = []
            for k, jid in enumerate(self.jid[side]):
                Jj = pin.getJointJacobian(self.model, self.data, jid, pin.LOCAL_WORLD_ALIGNED)[:, self.idv[side][k]]
                joints.append({"p": [round(float(v), 4) for v in self.data.oMi[jid].translation],
                               "axis": [round(float(v), 4) for v in Jj[3:]], "tau": round(float(tau_ext[k]), 2)})
            arms[side] = {"flange": [round(float(v), 4) for v in self.data.oMf[self.fid[side]].translation],
                          "force": [round(float(v), 2) for v in w[:3]], "torque": [round(float(v), 2) for v in w[3:]],
                          "tau_ext": [round(float(v), 2) for v in tau_ext], "joints": joints}
        return {"poses": poses, "arms": arms}
