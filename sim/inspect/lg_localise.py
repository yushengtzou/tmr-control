"""Front-panel localisation without a label: ALIKED keypoints + LightGlue matching against taught reference views.

Teach (once, PanelMatcher.__init__): a few RGB-D views of the front panels with the rack at a known pose; every
reference keypoint on the panel gets its 3D position in the rack frame from the depth image.

Localise (PanelMatcher.localise): match the wrist images to the references, lift the matched wrist pixels to 3D with
the wrist depth and the believed camera pose, and find the planar rigid transform (x, y, yaw; the rack stands on the
floor) that maps rack-frame points onto them, with RANSAC. Heights are not estimated, they are a check: a match
whose height disagrees is dropped (the low and top servers are the same model with the same front, 0.45 m apart).
Returns None unless enough matches agree, so the caller retries from another view exactly as with the label.

Needs torch, torchvision, kornia and lightglue (github.com/cvg/LightGlue, Apache-2.0; ALIKED weights BSD-3).
"""
import cv2
import mujoco
import numpy as np
import torch
from lightglue import ALIKED, LightGlue

CV_FROM_MJ = np.diag([1.0, -1.0, -1.0])
REF_VIEWS = ((0.0, 0.65), (-0.15, 0.50), (0.15, 0.50))   # (offset along the panel m, camera distance m)
PANEL_DEPTH = 0.03       # m, reference keypoints kept within this of the panel plane
Z_TOL = 0.015            # m, height agreement of a match (camera height is known from the Spine and arm)
XY_TOL = 0.006           # m, RANSAC inlier distance in the horizontal plane
MIN_INLIERS = 30
MIN_SPAN = 0.15          # m, inliers must spread this far along the panel (else yaw is not observable)


def backproject(K, Tc, uv, z):
    """Pixels + depth along the optical axis -> points in the frame Tc maps to (MuJoCo camera at pose Tc)."""
    pc = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0] * z, (uv[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
    return (Tc[:3, :3] @ (CV_FROM_MJ @ pc.T)).T + Tc[:3, 3]


def depth_at(dep, uv):
    u = np.clip(np.rint(uv[:, 0]).astype(int), 0, dep.shape[1] - 1)
    v = np.clip(np.rint(uv[:, 1]).astype(int), 0, dep.shape[0] - 1)
    return dep[v, u]


def rigid2d(A, B):
    """Least-squares yaw, t with B ~ R(yaw) A + t (2D)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return yaw, cb - R @ ca


def free_view(rig, d, lookat, dist, azimuth, elevation):
    """RGB, depth and camera pose (world <- MuJoCo camera) of a free camera with the wrist camera's intrinsics."""
    m = rig.m
    fovy0 = m.vis.global_.fovy
    m.vis.global_.fovy = m.cam_fovy[rig.cam["left"]]
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, azimuth, elevation
    rig.r_rgb.update_scene(d, cam, rig.opt)
    rgb = rig.r_rgb.render().copy()
    rig.r_dep.update_scene(d, cam, rig.opt)
    dep = rig.r_dep.render().copy()
    sc = rig.r_dep.scene.camera
    fwd, up = np.array(sc[0].forward, float), np.array(sc[0].up, float)
    Tc = np.eye(4)
    Tc[:3, :3] = np.stack([np.cross(fwd, up), up, -fwd], 1)
    Tc[:3, 3] = (np.array(sc[0].pos) + np.array(sc[1].pos)) / 2
    m.vis.global_.fovy = fovy0
    return rgb, dep, Tc


class PanelMatcher:
    def __init__(self, rig, marker, max_kp=2048, device=None, ref_views=REF_VIEWS):
        self.ref_views = ref_views
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ext = ALIKED(max_num_keypoints=max_kp).eval().to(self.dev)
        self.lg = LightGlue(features="aliked").eval().to(self.dev)
        self.K = rig.K
        self.refs = []          # (features, rack-frame 3D point per keypoint, valid mask, rgb)
        self.last = {}
        self._teach(rig, marker)

    @torch.no_grad()
    def _features(self, rgb):
        im = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1).float()[None] / 255.0
        return self.ext.extract(im[0])

    def _teach(self, rig, mk):
        """Reference RGB-D views of the front panels, rack at its nominal (known) pose, nominal light, no noise."""
        m = rig.m
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        mujoco.mj_forward(m, d)
        R = np.eye(4)
        R[:3, :3] = d.xmat[rig.rack_body].reshape(3, 3)
        R[:3, 3] = d.xpos[rig.rack_body]
        Rinv = np.linalg.inv(R)
        n = R[:3, :3] @ np.array(mk["normal"], float)
        lat = np.cross([0, 0, 1.0], n)
        c = R[:3, :3] @ np.array(mk["center"], float) + R[:3, 3]
        for off, dist in self.ref_views:
            rgb, dep, Tc = free_view(rig, d, c + lat * off, dist, np.degrees(np.arctan2(-n[1], -n[0])), 0.0)
            f = self._features(rgb)
            uv = f["keypoints"][0].cpu().numpy()
            P = backproject(self.K, Tc, uv, depth_at(dep, uv))
            P = (Rinv[:3, :3] @ P.T).T + Rinv[:3, 3]
            ok = (np.abs(P[:, 1] - mk["panel_y"]) < PANEL_DEPTH) & (np.abs(P[:, 0]) < 0.45)
            self.refs.append((f, P, ok, rgb))

    @torch.no_grad()
    def matches(self, frames):
        """All (rack-frame point, believed-world point) pairs from the frames against every reference."""
        A, B = [], []
        for rgb, dep, Tc in frames:
            f = self._features(rgb)
            uv = f["keypoints"][0].cpu().numpy()
            z = depth_at(dep, uv)
            W = backproject(self.K, Tc, uv, z)
            for fr, P, ok, _ in self.refs:
                mm = self.lg({"image0": fr, "image1": f})["matches"][0].cpu().numpy()
                if not len(mm):
                    continue
                keep = ok[mm[:, 0]] & (z[mm[:, 1]] > 0.05) & (z[mm[:, 1]] < 1.5)
                A.append(P[mm[keep, 0]])
                B.append(W[mm[keep, 1]])
        if not A:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.concatenate(A), np.concatenate(B)

    def localise(self, frames, rng=None, iters=400):
        """(yaw, x, y) of the rack in the believed world, or None. Details of the last call are in self.last."""
        rng = rng or np.random.default_rng(0)
        A, B = self.matches(frames)
        self.last = {"matches": len(A), "inliers": 0}
        zok = np.abs(A[:, 2] - B[:, 2]) < Z_TOL          # rack origin is on the floor: heights must agree
        A, B = A[zok], B[zok]
        self.last["z_ok"] = len(A)
        if len(A) < MIN_INLIERS:
            return None
        a, b = A[:, :2], B[:, :2]
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(a), 2, replace=False)
            if np.linalg.norm(a[i] - a[j]) < 0.08:
                continue
            yaw, t = rigid2d(a[[i, j]], b[[i, j]])
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            inl = np.linalg.norm(a @ R.T + t - b, axis=1) < XY_TOL
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < MIN_INLIERS:
            self.last["inliers"] = 0 if best is None else int(best.sum())
            return None
        for _ in range(2):                                # refit on the consensus set
            yaw, t = rigid2d(a[best], b[best])
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            best = np.linalg.norm(a @ R.T + t - b, axis=1) < XY_TOL
            if best.sum() < MIN_INLIERS:
                self.last["inliers"] = int(best.sum())
                return None
        span = float(np.ptp(a[best, 0]))
        self.last.update(inliers=int(best.sum()), span_m=round(span, 3),
                         ratio=round(float(best.mean()), 2))
        if span < MIN_SPAN:
            return None
        return float(yaw), float(t[0]), float(t[1])

    @torch.no_grad()
    def localise_pnp(self, frames, min_inliers=25, reproj=2.0):
        """Rack pose from a distance, where the depth is too coarse to lift pixels: PnP of the matched reference
        points (rack frame) against the wrist pixels, per frame; the frame with the most inliers wins. The rack
        stands on the floor, so a pose that tilts it (> 10 deg) or lifts its origin (> 0.2 m) is rejected; that also
        rejects the low/top server mix-up. Returns (yaw, x, y) in the believed world, or None."""
        self.last = {"inliers": 0}
        best = None
        for rgb, _, Tc in frames:
            f = self._features(rgb)
            uv = f["keypoints"][0].cpu().numpy()
            A, B = [], []
            for fr, P, ok, _ in self.refs:
                mm = self.lg({"image0": fr, "image1": f})["matches"][0].cpu().numpy()
                if len(mm):
                    keep = ok[mm[:, 0]]
                    A.append(P[mm[keep, 0]])
                    B.append(uv[mm[keep, 1]])
            if not A:
                continue
            A, B = np.concatenate(A).astype(np.float64), np.concatenate(B).astype(np.float64)
            if len(A) < min_inliers:
                continue
            ok, rvec, tvec, inl = cv2.solvePnPRansac(A, B, self.K, None, reprojectionError=reproj, iterationsCount=400)
            if not ok or inl is None or len(inl) < min_inliers:
                continue
            inl = inl.ravel()
            _, rvec, tvec = cv2.solvePnP(A[inl], B[inl], self.K, None, rvec, tvec, useExtrinsicGuess=True)
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
            C = np.eye(4)
            C[:3, :3] = CV_FROM_MJ
            M = Tc @ C @ M                                   # believed world <- rack
            tilt = float(np.degrees(np.arccos(np.clip(M[2, 2], -1, 1))))
            if tilt > 10 or abs(M[2, 3]) > 0.2:
                continue
            if best is None or len(inl) > best[0]:
                best = (len(inl), M, tilt)
        if best is None:
            return None
        n, M, tilt = best
        self.last = {"inliers": int(n), "tilt_deg": round(tilt, 2), "z0_m": round(float(M[2, 3]), 3)}
        return float(np.arctan2(M[1, 0], M[0, 0])), float(M[0, 3]), float(M[1, 3])
