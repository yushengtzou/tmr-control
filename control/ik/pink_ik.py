"""Differential IK for the Mobile FR3 Duo arms with Pink (a QP over Pinocchio), as a drop-in for DuoIK.

Only twist_step changes: the step is the solution of a small QP instead of damped least squares with joint
freezing. Everything around it is inherited from DuoIK (fk, Jacobian, pose_step's Cartesian P control and speed
limits, arm_gap), so the two can be compared on the same inputs.

Per step and per arm:
  FrameTask    the flange moves by twist * dt. Orientation is weighted orientation_cost (default 0.3) against
               position 1: with equal weights (DuoIK's) a rotation the arm cannot make (joint 7 at its limit)
               is chased by moving the flange up to 0.77 m off its position; at 0.3 it stays within ~13 mm
               (ik/bench_ik.py)
  PostureTask  optional (q_rest given): weak pull of the 7 joints toward q_rest, the redundant DOF (elbow)
  limits       hard QP constraints: joint position limits reduced by margin, joint speed <= dq_max

Each arm is its own 7-joint model (the rest of the robot locked). The twist does not depend on where the Spine is
(a pure z translation of both arms), so the models are built once with the Spine at 0 and set_spine needs nothing
extra here. If the QP has no solution the arm holds still for that step (info["error"]).
"""
import numpy as np
import pinocchio as pin
import pink
from pink.limits import ConfigurationLimit, VelocityLimit
from pink.tasks import FrameTask, PostureTask

from duo_ik import DuoIK, JOINTS


class PinkIK(DuoIK):
    def __init__(self, urdf_path, margin=0.10, tool=None, orientation_cost=0.3, posture_cost=1e-3, posture_gain=1.0,
                 solver="daqp"):
        super().__init__(urdf_path, margin=margin, tool=tool)
        if not np.allclose(self.tool.homogeneous, np.eye(4)):
            raise ValueError("PinkIK controls the flange only (tool offset not supported)")
        self.posture_cost, self.posture_gain, self.solver = posture_cost, posture_gain, solver
        self.arm = {}
        for side in ("left", "right"):
            keep = {f"{side}_{j}" for j in JOINTS}
            lock = [j for j in range(1, self.model.njoints) if self.model.names[j] not in keep]
            m = pin.buildReducedModel(self.model, lock, pin.neutral(self.model))
            m.lowerPositionLimit = self.lo[side].copy()     # DuoIK's margin-reduced limits, same joint order
            m.upperPositionLimit = self.hi[side].copy()
            assert [m.names[j] for j in range(1, m.njoints)] == [f"{side}_{j}" for j in JOINTS]
            config = pink.Configuration(m, m.createData(), np.clip(np.zeros(7), m.lowerPositionLimit,
                                                                    m.upperPositionLimit))
            frame = FrameTask(f"{side}_fr3v2_link8", position_cost=1.0, orientation_cost=orientation_cost)
            self.arm[side] = {"model": m, "config": config, "frame": frame, "posture": PostureTask(
                cost=posture_cost, gain=posture_gain), "limits": {}}

    def _limits(self, side, dq_max):
        """ConfigurationLimit + VelocityLimit at dq_max, built once per speed (they read the model when made)."""
        arm = self.arm[side]
        if dq_max not in arm["limits"]:
            m = arm["model"]
            m.velocityLimit = np.full(7, float(dq_max))
            arm["limits"][dq_max] = [ConfigurationLimit(m), VelocityLimit(m)]
        return arm["limits"][dq_max]

    def twist_step(self, side, q7, twist, dt, q_rest=None, dq_max=0.30, **_):
        """Same contract as DuoIK.twist_step (k_null, lam0, w0 are DuoIK's knobs and ignored here)."""
        q7 = np.asarray(q7, float)
        v = np.asarray(twist, float)
        arm = self.arm[side]
        lo, hi = self.lo[side], self.hi[side]
        J = self.jac(side, q7)
        w = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
        # The QP needs a start inside the limits; DuoIK lets a joint sit outside and only blocks moving further.
        config = arm["config"]
        config.update(np.clip(q7, lo, hi))
        T = config.get_transform_frame_to_world(f"{side}_fr3v2_link8")
        target = pin.SE3(pin.exp3(v[3:] * dt) @ T.rotation, T.translation + v[:3] * dt)
        arm["frame"].set_target(target)
        tasks = [arm["frame"]]
        if q_rest is not None and self.posture_cost > 0:
            arm["posture"].set_target(np.clip(np.asarray(q_rest, float), lo, hi))
            tasks.append(arm["posture"])
        info = {"manip": w, "scale": 1.0, "frozen": [], "damped": False}
        try:
            dq = pink.solve_ik(config, tasks, dt, solver=self.solver, limits=self._limits(side, dq_max),
                               safety_break=False)
        except Exception as e:  # noqa: BLE001  (infeasible QP: hold this step)
            info.update(achieved=np.zeros(6), error=repr(e), scale=0.0)
            return q7.copy(), info
        q_new = np.clip(q7 + dq * dt, np.minimum(lo, q7), np.maximum(hi, q7))   # never push further out of range
        achieved = J @ ((q_new - q7) / dt)
        n = float(np.linalg.norm(v))
        info["achieved"] = achieved
        info["scale"] = float(np.clip(achieved @ v / (n * n), 0.0, 1.0)) if n > 1e-9 else 1.0
        info["frozen"] = [i + 1 for i in range(7) if q_new[i] <= lo[i] + 1e-4 or q_new[i] >= hi[i] - 1e-4]
        return q_new, info
