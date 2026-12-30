"""Differential IK for the Mobile FR3 Duo arms: damped least squares with box constraints and a strict posture
priority ("dls-opt"). A drop-in for DuoIK: only twist_step changes; fk, Jacobian, pose_step and arm_gap are
inherited, so it is compared with DuoIK / PinkIK on the same inputs (ik/bench_ik.py).

Per step and per arm (7 joints, no extra libraries):
  bounds     each joint's velocity is boxed: |dq| <= dq_max, and near a position limit (DuoIK's margin-reduced
             limits) at most `limit_gain` of the remaining distance per step, the same rule as Pink's
             ConfigurationLimit. A joint already past a limit may stay but not move further out.
  task       minimise ||W (J dq - twist)||^2 + lam^2 ||dq||^2 within the box (active set over the 7 joints).
             W weights orientation by sqrt(orientation_weight) against position. 0.09 is the trade-off PinkIK makes
             with orientation_cost 0.3 (Pink squares task costs); larger weights chase unreachable rotations by
             moving the flange off its position (0.3: up to 0.32 m past joint 7's limit in ik/bench_ik.py);
             lam is DuoIK's damping, only near singularities. Unlike DuoIK, a joint at its speed or position bound
             is held at that bound and the others make up the difference, instead of the whole step being scaled
             down or the joint frozen at zero speed.
  posture    optional (q_rest given): k_null * (q_rest - q) projected into the null space of the task (on the
             joints not at a bound), then shortened to stay in the box: it moves the elbow without disturbing the
             flange, unlike a soft posture cost that trades against tracking.
"""
import math

import numpy as np

from duo_ik import DuoIK


def box_least_squares(A, b, lb, ub, lam2, iters=50):
    """argmin ||A x - b||^2 + lam2 ||x||^2 subject to lb <= x <= ub, with lb <= 0 <= ub (so x = 0 is feasible).
    Primal active set: from a feasible x, step toward the minimiser over the free variables until the first bound
    blocks (hold that variable there); at a minimiser, release a held variable whose gradient points into the box.
    Returns (x, free): free marks the variables not held at a bound."""
    n = A.shape[1]
    H = A.T @ A + (lam2 + 1e-12) * np.eye(n)
    c = A.T @ b
    x = np.zeros(n)
    held = np.zeros(n, bool)
    for _ in range(iters):
        free = ~held
        target = x.copy()
        if free.any():
            target[free] = np.linalg.solve(H[np.ix_(free, free)], c[free] - H[np.ix_(free, held)] @ x[held])
        d = target - x
        alpha, block = 1.0, -1
        for i in np.where(free & (np.abs(d) > 1e-15))[0]:
            bound = ub[i] if d[i] > 0 else lb[i]
            a = (bound - x[i]) / d[i]
            if a < alpha:
                alpha, block = max(a, 0.0), i
        x = x + alpha * d
        if block >= 0:                                  # a bound stopped the step: hold that variable on it
            x[block] = ub[block] if d[block] > 0 else lb[block]
            held[block] = True
            continue
        g = H @ x - c                                   # minimiser over the free set: check the held ones
        release = held & (((x <= lb + 1e-12) & (g < -1e-12)) | ((x >= ub - 1e-12) & (g > 1e-12)))
        release &= ub - lb > 1e-12                      # lb == ub: nowhere to go
        if not release.any():
            return x, ~held
        held[int(np.argmax(np.where(release, np.abs(g), -1.0)))] = False
    return np.clip(x, lb, ub), ~held


class DlsOptIK(DuoIK):
    def __init__(self, urdf_path, margin=0.10, tool=None, orientation_weight=0.09, k_null=0.5, limit_gain=0.5):
        super().__init__(urdf_path, margin=margin, tool=tool)
        self.w_task = np.r_[np.ones(3), np.full(3, math.sqrt(orientation_weight))]
        self.k_null, self.limit_gain = k_null, limit_gain

    def twist_step(self, side, q7, twist, dt, q_rest=None, dq_max=0.30, lam0=0.05, w0=0.03, **_):
        """Same contract as DuoIK.twist_step (DuoIK's k_null argument is ignored: the constructor's is used)."""
        q7 = np.asarray(q7, float)
        v = np.asarray(twist, float)
        lo, hi = self.lo[side], self.hi[side]
        J = self.jac(side, q7)
        w = math.sqrt(max(np.linalg.det(J @ J.T), 0.0))
        lam2 = 0.0 if w >= w0 else (lam0 * (1.0 - w / w0)) ** 2
        # velocity box: speed limit, then position limits approached at limit_gain of the gap per step;
        # never forced to move (a joint outside its range may stay, only not go further out)
        lb = np.minimum(np.maximum(-dq_max, self.limit_gain * (lo - q7) / dt), 0.0)
        ub = np.maximum(np.minimum(dq_max, self.limit_gain * (hi - q7) / dt), 0.0)
        A, b = self.w_task[:, None] * J, self.w_task * v
        dq, free = box_least_squares(A, b, lb, ub, lam2)
        if q_rest is not None and self.k_null > 0 and free.sum() > 0:
            Af = A[:, free]
            Jp = Af.T @ np.linalg.inv(Af @ Af.T + (lam2 + 1e-9) * np.eye(6))
            dn = (np.eye(int(free.sum())) - Jp @ Af) @ (self.k_null * (np.asarray(q_rest, float)[free] - q7[free]))
            x = dq[free]
            alpha = 1.0                                  # longest part of the posture step that stays in the box
            for xi, di, l, u in zip(x, dn, lb[free], ub[free]):
                if di > 1e-12:
                    alpha = min(alpha, max(0.0, (u - xi) / di))
                elif di < -1e-12:
                    alpha = min(alpha, max(0.0, (l - xi) / di))
            dq[free] = x + alpha * dn
        q_new = np.clip(q7 + dq * dt, np.minimum(lo, q7), np.maximum(hi, q7))   # never push further out of range
        achieved = J @ ((q_new - q7) / dt)
        n = float(np.linalg.norm(v))
        return q_new, {"manip": w, "damped": lam2 > 0, "achieved": achieved,
                       "scale": float(np.clip(achieved @ v / (n * n), 0.0, 1.0)) if n > 1e-9 else 1.0,
                       "frozen": [i + 1 for i in range(7) if q_new[i] <= lo[i] + 1e-4 or q_new[i] >= hi[i] - 1e-4]}
