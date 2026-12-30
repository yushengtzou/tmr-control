"""Obstacles the rack model does not have (a door leaf at an unknown angle, a hanging cable, a cart), from the wrist
depth cameras.

integrate(): a depth pixel is an obstacle point when it is at least NEARER m closer than the planning model predicts
for that pixel. The prediction is a depth render of the planning model (believed base pose, measured joints,
estimated rack pose) from the same camera, so the robot itself, the rack and the floor explain themselves and need no
separate filters; the prediction is min-filtered over a few pixels so a silhouette that is a pixel or two off does
not count. Points go into a voxel grid in the believed world; a voxel is occupied once MIN_HITS frames hit it.

field(): Euclidean distance (m) from every voxel centre to the nearest occupied voxel, shrunk by the voxel's half
diagonal so it is a lower bound on the distance to the surface. The planner samples it at its collision spheres.

Unseen space: every ray also marks the voxels it passed through as seen free. Where a column (same x, y) holds an
occupied voxel, the voxels of that column no ray has passed through count as occupied too: a door seen between 0.9
and 1.9 m is taken to reach the floor until a camera sees under it. Columns with nothing occupied count as free.
"""
import cv2
import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt

VOXEL = 0.02
EXTENT = (1.3, 1.3, 2.2)      # half size in x, y around the rack origin; height from the floor (m)
NEARER = 0.03                 # m, closer than the model's prediction by this much = not in the model
RANGE = (0.08, 1.3)           # m, depth range used
MIN_HITS = 2
OBST_GROUP = 2                # geom group of the unmodelled obstacles in the simulated scene (hidden in predictions)


class DepthMap:
    def __init__(self, rig):
        self.shape = tuple(int(round(2 * e / VOXEL)) for e in EXTENT[:2]) + (int(round(EXTENT[2] / VOXEL)),)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = rig.opt.geomgroup
        self.opt.geomgroup[OBST_GROUP] = 0
        self.r = mujoco.Renderer(rig.m, rig.r_dep.height, rig.r_dep.width)
        self.r.enable_depth_rendering()
        self.reset()

    def reset(self):
        self.active = False
        self.rack_est = None
        self.hits = np.zeros(self.shape, np.uint16)
        self.seen_free = np.zeros(self.shape, bool)
        self.dirty = True
        self._field = None
        self.frames = 0

    def start(self, rack_est):
        """Begin mapping around a localised rack (before that the model's rack pose is too far off to predict)."""
        self.reset()
        self.rack_est = np.array(rack_est)
        self.origin = self.rack_est[:3, 3] - [EXTENT[0], EXTENT[1], 0.0]
        self.origin[2] = 0.0
        self.active = True

    def predicted(self, rig, side):
        """Depth the planning model predicts for this wrist camera, and the camera pose (believed world)."""
        m, ik = rig.m, rig.ik
        rig._ik_sync(rig.d.qpos[rig.sp_q])
        saved = m.body_pos[rig.rack_body].copy(), m.body_quat[rig.rack_body].copy()
        rig._set_rack_pose(self.rack_est)
        mujoco.mj_kinematics(m, ik)
        mujoco.mj_comPos(m, ik)
        mujoco.mj_camlight(m, ik)
        self.r.update_scene(ik, rig.cam[side], self.opt)
        pred = self.r.render().copy()
        c = rig.cam[side]
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = ik.cam_xmat[c].reshape(3, 3), ik.cam_xpos[c]
        m.body_pos[rig.rack_body], m.body_quat[rig.rack_body] = saved
        return pred, Tc

    def integrate(self, rig, side, dep):
        if not self.active:
            return 0
        pred, Tc = self.predicted(rig, side)
        pred = cv2.erode(pred, np.ones((7, 7), np.uint8))               # nearest prediction in the neighbourhood
        K = rig.K
        # free space: voxels along every 6th pixel's ray, up to just short of the measured depth
        vs, us = np.mgrid[0:dep.shape[0]:6, 0:dep.shape[1]:6]
        zr = np.clip(dep[vs, us].ravel(), 0.0, RANGE[1]) - NEARER
        t = np.arange(RANGE[0], RANGE[1], VOXEL * 0.8)
        dirs = np.stack([(us.ravel() - K[0, 2]) / K[0, 0], -(vs.ravel() - K[1, 2]) / K[1, 1], -np.ones(us.size)], 1)
        fp = (dirs[:, None, :] * t[None, :, None])[t[None, :] < zr[:, None]]
        fi = np.floor((fp @ Tc[:3, :3].T + Tc[:3, 3] - self.origin) / VOXEL).astype(int)
        fi = fi[np.all((fi >= 0) & (fi < self.shape), 1)]
        self.seen_free[fi[:, 0], fi[:, 1], fi[:, 2]] = True
        self.dirty = True
        mask = (dep > RANGE[0]) & (dep < RANGE[1]) & (dep < pred - NEARER)
        mask[1::2] = False
        mask[:, 1::2] = False
        v, u = np.nonzero(mask)
        if not len(u):
            self.frames += 1
            return 0
        z = dep[v, u]
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, -(v - K[1, 2]) / K[1, 1] * z, -z], 1)     # MuJoCo camera axes
        pw = pc @ Tc[:3, :3].T + Tc[:3, 3]
        idx = np.floor((pw - self.origin) / VOXEL).astype(int)
        ok = np.all((idx >= 0) & (idx < self.shape), 1) & (pw[:, 2] > 0.04)
        idx = np.unique(idx[ok], axis=0)                                  # one hit per voxel per frame
        self.hits[idx[:, 0], idx[:, 1], idx[:, 2]] += 1
        self.dirty = True
        self.frames += 1
        return len(idx)

    def occupied(self):
        """Voxels hit by MIN_HITS frames."""
        return self.hits >= MIN_HITS

    def blocked(self):
        """occupied(), plus the never-seen-through voxels of every column that has an occupied voxel."""
        occ = self.occupied()
        return occ | (occ.any(2)[:, :, None] & ~self.seen_free)

    def field(self):
        """(origin, voxel, distance grid [X, Y, Z] in m) or None when nothing is occupied."""
        if self.dirty:
            occ = self.blocked()
            self._field = None
            if occ.any():
                dist = distance_transform_edt(~occ) * VOXEL - VOXEL * np.sqrt(3) / 2
                self._field = (self.origin + VOXEL / 2, VOXEL, dist.astype(np.float32))
            self.dirty = False
        return self._field

    def points(self):
        """Occupied voxel centres (believed world)."""
        return np.argwhere(self.occupied()) * VOXEL + self.origin + VOXEL / 2
