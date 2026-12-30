"""Differential IK for the Mobile FR3 Duo arms with Pinocchio.

Frame convention: everything is expressed in the TMR base frame (URDF root): x forward, y left, z up.
The controlled frame is the arm flange (<side>_fr3v2_link8) plus an optional fixed tool offset.
Pure computation: this module never talks to the robot.
"""
import math
import numpy as np
import pinocchio as pin

JOINTS = [f"fr3v2_joint{i}" for i in range(1, 8)]
SPINE_JOINT = "franka_spine_vertical_joint"


class DuoIK:
    def __init__(self, urdf_path, margin=0.10, tool=None):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.margin = margin
        self.qfull = pin.neutral(self.model)
        self.idx = {}      # side -> 7 indices into q
        self.idv = {}      # side -> 7 indices into v (differs from q: the wheels are continuous joints)
        self.fid = {}
        self.lo = {}
        self.hi = {}
        for side in ("left", "right"):
            ids = [self.model.getJointId(f"{side}_{j}") for j in JOINTS]
            assert all(i < self.model.njoints for i in ids), f"missing joints for {side}"
            self.idx[side] = [self.model.joints[i].idx_q for i in ids]
            self.idv[side] = [self.model.joints[i].idx_v for i in ids]
            assert all(self.model.joints[i].nq == 1 for i in ids)
            self.fid[side] = self.model.getFrameId(f"{side}_fr3v2_link8")
            assert self.fid[side] < self.model.nframes
            self.lo[side] = self.model.lowerPositionLimit[self.idx[side]] + margin
            self.hi[side] = self.model.upperPositionLimit[self.idx[side]] - margin
        sj = self.model.getJointId(SPINE_JOINT)
        self.spine_idx = self.model.joints[sj].idx_q if sj < self.model.njoints else None
        self.tool = tool if tool is not None else pin.SE3.Identity()   # flange -> controlled point

    def set_spine(self, h):
        if self.spine_idx is not None:
            self.qfull[self.spine_idx] = h

    def _q(self, side, q7):
        q = self.qfull.copy()
        q[self.idx[side]] = q7
        return q

    def fk(self, side, q7):
        """Pose of the controlled frame in the TMR base frame."""
        q = self._q(side, np.asarray(q7, float))
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacement(self.model, self.data, self.fid[side])
        return self.data.oMf[self.fid[side]] * self.tool

    def jac(self, side, q7):
        """6x7 Jacobian of the controlled point: world-aligned axes, [linear; angular]."""
        q = self._q(side, np.asarray(q7, float))
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacement(self.model, self.data, self.fid[side])
        J = pin.getFrameJacobian(self.model, self.data, self.fid[side], pin.LOCAL_WORLD_ALIGNED)[:, self.idv[side]].copy()
        r = self.data.oMf[self.fid[side]].rotation @ self.tool.translation   # flange origin -> controlled point
        J[:3, :] += -pin.skew(r) @ J[3:, :]
        return J

    def manip(self, side, q7):
        J = self.jac(side, q7)
        return float(math.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    def twist_step(self, side, q7, twist, dt, q_rest=None, dq_max=0.30, k_null=0.5, lam0=0.05, w0=0.03):
        """One differential-IK step. twist = [vx vy vz wx wy wz] of the controlled point, base frame axes.
        Returns (q_new, info). The step is scaled down uniformly if any joint would exceed dq_max, and
        joints at their (margin-reduced) limit are frozen and the step re-solved without them."""
        q7 = np.asarray(q7, float)
        v = np.asarray(twist, float)
        J = self.jac(side, q7)
        w = math.sqrt(max(np.linalg.det(J @ J.T), 0.0))
        lam2 = 0.0 if w >= w0 else (lam0 * (1.0 - w / w0)) ** 2      # damping only near singularities
        lo, hi = self.lo[side], self.hi[side]
        free = np.ones(7, bool)
        dq = np.zeros(7)
        for _ in range(4):
            Jf = J[:, free]
            Jp = Jf.T @ np.linalg.inv(Jf @ Jf.T + (lam2 + 1e-9) * np.eye(6))
            d = Jp @ v
            if q_rest is not None and k_null > 0:
                N = np.eye(int(free.sum())) - Jp @ Jf
                d = d + N @ (k_null * (np.asarray(q_rest, float)[free] - q7[free]))
            dq[:] = 0.0
            dq[free] = d
            qn = q7 + dq * dt
            bad = free & (((qn < lo) & (dq < 0)) | ((qn > hi) & (dq > 0)))
            if not bad.any():
                break
            free &= ~bad
            if free.sum() < 6:
                dq[:] = 0.0
                break
        scale = 1.0
        m = float(np.max(np.abs(dq))) if dq.size else 0.0
        if m > dq_max:
            scale = dq_max / m
            dq *= scale
        q_new = np.clip(q7 + dq * dt, np.minimum(lo, q7), np.maximum(hi, q7))   # never push further out of range
        achieved = J @ ((q_new - q7) / dt)
        return q_new, {"manip": w, "scale": scale, "frozen": [int(i) + 1 for i in np.where(~free)[0]],
                       "achieved": achieved, "damped": lam2 > 0}

    def pose_step(self, side, q7, target, dt, v_max=0.10, w_max=0.5, kp=4.0, v_ff=None, w_ff=None, **kw):
        """Step toward a target pose (pin.SE3, base frame) with Cartesian speed limits.
        v_ff / w_ff: optional feed-forward velocity of a moving target (base frame). Without it a target moving
        at speed v is followed v/kp behind (P control only); with it the lag is only what the limits impose."""
        cur = self.fk(side, q7)
        ep = target.translation - cur.translation
        er = cur.rotation @ pin.log3(cur.rotation.T @ target.rotation)
        v = kp * ep + (np.asarray(v_ff, float) if v_ff is not None else 0.0)
        n = np.linalg.norm(v)
        if n > v_max:
            v *= v_max / n
        wv = kp * er + (np.asarray(w_ff, float) if w_ff is not None else 0.0)
        n = np.linalg.norm(wv)
        if n > w_max:
            wv *= w_max / n
        q_new, info = self.twist_step(side, q7, np.r_[v, wv], dt, **kw)
        info["pos_err"] = float(np.linalg.norm(ep))
        info["rot_err"] = float(np.linalg.norm(er))
        return q_new, info


def _seg_dist(p1, q1, p2, q2):
    """Minimum distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, min(max(f / e, 0.0), 1.0)
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


SKELETON_LINKS = ["link2", "link3", "link4", "link5", "link6", "link7", "link8"]


def _skeleton(self, side, q7, tool_len=0.25):
    """Centre-line points of one arm from link2 to the flange, plus a point tool_len beyond the flange
    along the flange axis (a generous stand-in for whatever tool is mounted)."""
    q = self._q(side, np.asarray(q7, float))
    pin.forwardKinematics(self.model, self.data, q)
    pts = []
    for l in SKELETON_LINKS:
        f = self.model.getFrameId(f"{side}_fr3v2_{l}")
        pin.updateFramePlacement(self.model, self.data, f)
        pts.append(self.data.oMf[f].translation.copy())
    T = self.data.oMf[self.model.getFrameId(f"{side}_fr3v2_link8")]
    pts.append(T.translation + T.rotation[:, 2] * tool_len)
    return pts


def _arm_gap(self, q_left, q_right, tool_len=0.25):
    """Smallest distance between the two arms' centre lines (m). Surfaces are closer than this by the
    two link radii (roughly 0.06-0.09 m each)."""
    A, B = self.skeleton("left", q_left, tool_len), self.skeleton("right", q_right, tool_len)
    return min(_seg_dist(A[i], A[i + 1], B[j], B[j + 1]) for i in range(len(A) - 1) for j in range(len(B) - 1))


DuoIK.skeleton = _skeleton
DuoIK.arm_gap = _arm_gap
