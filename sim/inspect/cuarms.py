"""cuArms, re-implemented from the paper for the Mobile FR3 Duo's two arms.

cuArms: GPU-Accelerated Conflict-Based Planning for Multi-Arm Manipulation (anonymous, under review;
https://cuarms.github.io/). No code is released; this follows Sec. IV and Alg. 1 of the paper:

  1. Multi-modal roadmap per arm (Sec. IV-A): a PRM in joint space that is built once and reused. For each new
     problem (base stand, Spine height, estimated rack pose) only validity masks of its nodes and edges are
     recomputed on the GPU, the paper's "mode-validity mask". Task configurations (camera viewpoints) are added as
     nodes and connected by steering. Skills (a dwell for the wrist camera to take pictures) are edges that stay on
     a node for a whole number of ticks.
  2. Heuristics (Alg. 1 line 3): backward Dijkstra from every task target, with unit edge costs, plus the cost of
     the stages still to come.
  3. Conflict-driven search (Sec. IV-B): LaCAM depth-first search with lazy constraints; successors come from PIBT.
     Inter-arm conflicts of all candidate pairs are computed up front, in one GPU batch per search node (the
     conflict table), and PIBT only looks them up.
  4. Anytime refinement (Sec. IV-C): batched shortcutting on the GPU, single-arm and composite (both arms), applied
     greedily by cost improvement.

The skeleton scheduler (which arm visits which viewpoint, in what order) is a greedy Hungarian matcher, as in the
paper's RoboBallet experiment, and several perturbed skeletons are tried (Sec. V).

What the paper leaves open and is chosen here: collision spheres fitted to the FR3 collision meshes; one tick =
STEP rad (L_inf) of joint motion; SUB substeps per tick for collision checks; roadmap size; the refinement batch.

All batched geometry is in TorchGeometry (forward kinematics, sphere-box and sphere-sphere clearance). The planner
only calls its methods, so a different backend (for example an FPGA) can replace it.
"""
import collections
import time

import mujoco
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

STEP = 0.20            # rad, L_inf joint change per tick (= one roadmap edge)
SUB = 4                # collision substeps per tick (0.05 rad)
ENV_MARGIN = 0.004     # m, sphere clearance to the rack (the spheres already over-cover the meshes by ~1 cm)
ARM_MARGIN = 0.010     # m, sphere clearance between the arms
N_UNIFORM = 1500       # base roadmap: uniform samples
N_STOW = 1000          # base roadmap: samples around the stowed pose
K_NN = 8
VIEW_K = 6             # spheres along a camera's line of sight (the skill's bounding volume B_j)
FAR = 1.0e3
COST_W = {"makespan": 1.0, "completion": 1.0, "distance": 0.1}   # paper's API defaults


# ----------------------------------------------------------------------------------------- geometry backend
def _quat_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _fit_spheres(V, n=14, tries=4):
    """Spheres covering a vertex cloud: k-means clusters, one sphere per cluster (centre = cluster box centre,
    radius = farthest vertex), the best of a few seeds by total volume. Every vertex is inside a sphere."""
    k = min(n, len(V))
    best = None
    for seed in range(tries):
        _, lab = kmeans2(V, k, seed=seed, minit="++")
        sph = []
        for j in range(k):
            P = V[lab == j]
            if len(P):
                c = 0.5 * (P.min(0) + P.max(0))
                sph.append((c, float(np.linalg.norm(P - c, axis=1).max())))
        vol = sum(r ** 3 for _, r in sph)
        if best is None or vol < best[0]:
            best = (vol, sph)
    return best[1]


class TorchGeometry:
    """Batched geometry on the GPU. Methods: set_root, set_env, set_field, spheres, env_clearance, pair_clearance."""

    def __init__(self, m, d, sides, joints, device=None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dd = mujoco.MjData(m)
        dd.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, dd)
        self.arm = {}
        for s in sides:
            col = {m.joint(f"{s}_{j}").id: k for k, j in enumerate(joints)}
            root = m.body(f"{s}_fr3v2_link0").id
            bodies = [b for b in range(m.nbody) if m.body(b).name.startswith(f"{s}_fr3v2_") and b != root]
            idx = {root: -1}
            links = []
            for b in bodies:                      # MuJoCo orders parents before children
                p = m.body_parentid[b]
                if p not in idx:
                    continue
                idx[b] = len(links)
                jid = [j for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]) if j in col]
                Xp = np.eye(4)
                Xp[:3, :3], Xp[:3, 3] = dd.xmat[p].reshape(3, 3), dd.xpos[p]
                Xb = np.eye(4)
                Xb[:3, :3], Xb[:3, 3] = dd.xmat[b].reshape(3, 3), dd.xpos[b]
                if jid:                           # hinge: static offset, then a rotation about the joint axis
                    j = jid[0]
                    assert np.allclose(m.jnt_pos[j], 0)
                    links.append((idx[p], _quat_mat(m.body_quat[b]), m.body_pos[b].copy(), m.jnt_axis[j].copy(), col[j]))
                else:                             # fixed (fingers held at their current opening)
                    rel = np.linalg.inv(Xp) @ Xb
                    links.append((idx[p], rel[:3, :3], rel[:3, 3], None, -1))
            # spheres from the arm's collision geoms (meshes, finger boxes), in each body's frame
            sph = []
            for k, b in enumerate([b for b in bodies if b in idx]):
                V = []
                for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                    if not (m.geom_contype[g] & 6):          # arm collision geoms (left 2, right 4)
                        continue
                    Rg, pg = _quat_mat(m.geom_quat[g]), m.geom_pos[g]
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                        mid = m.geom_dataid[g]
                        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                        h = m.geom_size[g]
                        v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                    else:
                        continue
                    V.append(v @ Rg.T + pg)
                if V:
                    sph += [(k, c, r) for c, r in _fit_spheres(np.concatenate(V))]
            t = lambda x: torch.tensor(np.asarray(x, np.float32), device=self.dev)   # noqa: E731
            self.arm[s] = {
                "links": links, "root": root,
                "R0": t([L[1] for L in links]), "p0": t([L[2] for L in links]),
                "axis": t([L[3] if L[3] is not None else np.zeros(3) for L in links]),
                "sb": torch.tensor([x[0] for x in sph], device=self.dev),
                "sc": t([x[1] for x in sph]), "sr": t([x[2] for x in sph]),
                "rootR": torch.eye(3, device=self.dev), "rootp": torch.zeros(3, device=self.dev)}
        self.env = None
        self.field = None          # distance field of sensed obstacles (depth_map.py), or None
        self._field_src = None

    def set_field(self, field):
        """field: (centre of voxel [0, 0, 0], voxel size, distances [X, Y, Z] in m) or None."""
        if field is None:
            self.field = self._field_src = None
        elif field[2] is not self._field_src:
            self._field_src = field[2]
            g = torch.tensor(field[2], device=self.dev).permute(2, 1, 0)[None, None]       # [1, 1, Z, Y, X]
            n = torch.tensor(field[2].shape, device=self.dev, dtype=torch.float32)
            self.field = (g, torch.tensor(np.asarray(field[0], np.float32), device=self.dev), field[1] * (n - 1) / 2)

    def field_clearance(self, side, P):
        """Min over the arm's spheres of (distance to the sensed obstacles - sphere radius), per configuration [B]."""
        g, o, half = self.field
        x = ((P - o) / half - 1).reshape(1, -1, 1, 1, 3)
        dist = torch.nn.functional.grid_sample(g, x, mode="bilinear", padding_mode="border", align_corners=True)
        return (dist.reshape(P.shape[0], P.shape[1]) - self.arm[side]["sr"][None]).amin(1)

    def n_spheres(self, side):
        return len(self.arm[side]["sr"])

    def set_root(self, side, R, p):
        self.arm[side]["rootR"] = torch.tensor(np.asarray(R, np.float32), device=self.dev)
        self.arm[side]["rootp"] = torch.tensor(np.asarray(p, np.float32), device=self.dev)

    def set_env(self, centers, rots, halves):
        t = lambda x: torch.tensor(np.asarray(x, np.float32), device=self.dev)   # noqa: E731
        self.env = (t(centers), t(rots), t(halves))

    def spheres(self, side, Q):
        """Q [B, 7] (numpy or tensor) -> sphere centres [B, S, 3] in the world."""
        A = self.arm[side]
        Q = torch.as_tensor(Q, dtype=torch.float32, device=self.dev)
        B = Q.shape[0]
        Rw, pw = [], []
        for k, (par, _, _, axis, col) in enumerate(A["links"]):
            Rp = A["rootR"].expand(B, 3, 3) if par < 0 else Rw[par]
            pp = A["rootp"].expand(B, 3) if par < 0 else pw[par]
            R = Rp @ A["R0"][k]
            p = pp + (Rp @ A["p0"][k])
            if axis is not None:
                ax = A["axis"][k]
                q = Q[:, col]
                K = torch.zeros(3, 3, device=self.dev)
                K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -ax[2], ax[1], ax[2], -ax[0], -ax[1], ax[0]
                s, c = torch.sin(q)[:, None, None], torch.cos(q)[:, None, None]
                R = R @ (torch.eye(3, device=self.dev) + s * K + (1 - c) * (K @ K))
            Rw.append(R)
            pw.append(p)
        Rw, pw = torch.stack(Rw, 1), torch.stack(pw, 1)          # [B, L, 3, 3], [B, L, 3]
        sb = A["sb"]
        return torch.einsum("bsij,sj->bsi", Rw[:, sb], A["sc"]) + pw[:, sb]

    def env_clearance(self, side, Q, chunk=32768):
        """Min signed distance from the arm's spheres to the environment boxes, per configuration [B]."""
        c, R, h = self.env
        r = self.arm[side]["sr"]
        out = []
        for i in range(0, len(Q), chunk):
            P = self.spheres(side, Q[i:i + chunk])
            loc = torch.einsum("bskj,kji->bski", P[:, :, None, :] - c[None, None], R)
            q = loc.abs() - h
            dist = q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)
            clr = (dist - r[None, :, None]).amin((1, 2))
            if self.field is not None:
                clr = torch.minimum(clr, self.field_clearance(side, P))
            out.append(clr)
        return torch.cat(out) if out else torch.zeros(0, device=self.dev)

    def view_clearance(self, Pa, ra, Pb, rb, na, nb):
        """Like pair_clearance, with explicit radii ([..., Sa] / [..., Sb] or [Sa] / [Sb]); spheres past index na / nb
        are line-of-sight volumes, and two of those never conflict with each other."""
        D = torch.cdist(Pa, Pb) - ra[..., :, None] - rb[..., None, :]
        D[..., na:, nb:] = FAR
        return D.amin((-1, -2))

    def pair_clearance(self, sa, Pa, sb, Pb):
        """Pa [..., Sa, 3], Pb [..., Sb, 3] (same leading dims) -> min sphere clearance [...]."""
        D = torch.cdist(Pa, Pb) - self.arm[sa]["sr"][:, None] - self.arm[sb]["sr"][None, :]
        return D.amin((-1, -2))


# ----------------------------------------------------------------------------------------- roadmaps
def _chain(qa, qb):
    n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / STEP - 1e-9)))
    return [qa + (qb - qa) * k / n for k in range(1, n)], n


class Roadmap:
    """One arm's PRM. Nodes are joint configurations; every edge is at most STEP (L_inf), i.e. one tick."""

    def __init__(self, geo, side, lo, hi, stow, seed=0):
        rng = np.random.default_rng(seed)
        self.geo, self.side, self.lo, self.hi = geo, side, lo, hi
        S = np.r_[rng.uniform(lo, hi, (N_UNIFORM, 7)),
                  np.clip(stow + rng.normal(0, 0.5, (N_STOW, 7)), lo, hi), stow[None]]
        self.Q = np.zeros((0, 7))
        self.E = np.zeros((0, 2), int)
        self.stow_i = N_UNIFORM + N_STOW          # index of the stowed pose
        self._add(S, k=K_NN)
        self.base_n, self.base_e = len(self.Q), len(self.E)

    def _add(self, S, k=K_NN, among=None):
        """Add samples S and densified kNN edges to existing nodes (all of them, or the indices `among`)."""
        n0 = len(self.Q)
        Q = np.r_[self.Q, S]
        new = np.arange(n0, len(Q))
        cand = np.arange(len(Q)) if among is None else np.r_[among, new]
        tree = cKDTree(Q[cand])
        _, nn = tree.query(S, k=min(k + 1, len(cand)))
        pairs = set()
        for a, row in zip(new, nn):
            for b in cand[np.atleast_1d(row)]:
                if b != a:
                    pairs.add((min(a, b), max(a, b)))
        extra, E = [], []
        nxt = len(Q)
        for a, b in pairs:
            mid, _ = _chain(Q[a], Q[b])
            ids = [a] + list(range(nxt, nxt + len(mid))) + [b]
            extra += mid
            nxt += len(mid)
            E += list(zip(ids[:-1], ids[1:]))
        self.Q = np.r_[Q, np.array(extra).reshape(-1, 7)]
        self.E = np.r_[self.E, np.array(E, int).reshape(-1, 2)]
        return new

    def snapshot(self):
        return len(self.Q), len(self.E)

    def restore(self, snap):
        self.Q, self.E = self.Q[:snap[0]], self.E[:snap[1]]


class Space:
    """A roadmap with its validity masks for one problem (fixed root pose and environment)."""

    def __init__(self, rm):
        self.rm, self.geo, self.side = rm, rm.geo, rm.side
        self.snap = rm.snapshot()
        self.node_ok = np.zeros(0, bool)
        self.edge_ok = np.zeros(0, bool)
        self._validate()

    def _validate(self):
        rm, geo = self.rm, self.geo
        n0, e0 = len(self.node_ok), len(self.edge_ok)
        Qn = rm.Q[n0:]
        ok_n = (geo.env_clearance(self.side, Qn) > ENV_MARGIN).cpu().numpy() if len(Qn) else np.zeros(0, bool)
        self.node_ok = np.r_[self.node_ok, ok_n]
        E = rm.E[e0:]
        if len(E):
            qa, qb = rm.Q[E[:, 0]], rm.Q[E[:, 1]]
            u = (np.arange(1, SUB) / SUB)[None, :, None]
            mids = (qa[:, None] + (qb - qa)[:, None] * u).reshape(-1, 7)
            ok_m = (geo.env_clearance(self.side, mids) > ENV_MARGIN).cpu().numpy().reshape(len(E), SUB - 1).all(1)
            ok_e = ok_m & self.node_ok[E[:, 0]] & self.node_ok[E[:, 1]]
        else:
            ok_e = np.zeros(0, bool)
        self.edge_ok = np.r_[self.edge_ok, ok_e]
        self._adj()

    def _adj(self):
        E = self.rm.E[self.edge_ok]
        n = len(self.rm.Q)
        A = csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
        self.A = A
        self.nbr = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(n)]

    def add(self, qs, k=10):
        valid = np.flatnonzero(self.node_ok)
        new = self.rm._add(np.atleast_2d(qs), k=k, among=valid)
        self._validate()
        return new

    def connect(self, q, start, rng, rounds=8):
        """Add q as a node and steer it into the component of `start` (RRT-like sampling toward start)."""
        i = int(self.add(q)[0])
        if not self.node_ok[i]:
            return None
        for r in range(rounds):
            _, lab = connected_components(self.A, directed=False)
            if lab[i] == lab[start]:
                return i
            sig = 0.15 * (1 + r)
            u = rng.uniform(0, 1, (48, 1))
            line = q + (self.rm.Q[start] - q) * u + rng.normal(0, sig * 0.5, (48, 7))
            cloud = q + rng.normal(0, sig, (48, 7))
            self.add(np.clip(np.r_[line, cloud], self.rm.lo, self.rm.hi), k=8)
        _, lab = connected_components(self.A, directed=False)
        return i if lab[i] == lab[start] else None

    def close(self):
        self.rm.restore(self.snap)


# ----------------------------------------------------------------------------------------- search (LaCAM + PIBT)
def view_spheres(cam, target, r_target, k=VIEW_K):
    """Line of sight from a camera to its target as k spheres, widening toward the target (radius r_target there).
    The first quarter next to the camera is left out: the camera's own arm is there."""
    u = np.linspace(0.25, 1.0, k)[:, None]
    C = np.asarray(cam) + (np.asarray(target) - np.asarray(cam)) * u
    return C, 0.015 + (r_target - 0.015) * u[:, 0]


class Agent:
    """One arm in one problem: its space, start node, stages [(target node, dwell ticks, tag)], heuristics, and per
    stage an optional line-of-sight volume that the other arms must keep out of during that stage's dwell."""

    def __init__(self, side, space, start, stages, views=None):
        self.side, self.sp, self.start, self.stages = side, space, start, stages
        self.views = list(views) if views is not None else [None] * len(stages)
        K = len(stages)
        D = [dijkstra(space.A, directed=False, indices=t, unweighted=True) for t, _, _ in stages]
        rest = np.zeros(K + 1)
        for k in range(K - 1, -1, -1):
            nxt = 0.0 if k == K - 1 else D[k + 1][stages[k][0]]
            rest[k] = stages[k][1] + nxt + rest[k + 1]
        self.h = [D[k] + rest[k] for k in range(K)] + [D[-1]]   # stage K (done): stay at the last target
        self.K = K

    def advance(self, v, k, c):
        while k < self.K and v == self.stages[k][0] and self.stages[k][1] == 0:
            k, c = k + 1, 0
        return v, k, c

    def view_radii(self, st):
        k = st[1]
        v = self.views[k] if k < self.K else None
        return np.zeros(VIEW_K) if v is None else v[1]

    def view_points(self, st, cands):
        """[U, VIEW_K, 3]: the line of sight for skill candidates (camera dwell), far away for anything else."""
        k = st[1]
        v = self.views[k] if k < self.K else None
        out = np.full((len(cands), VIEW_K, 3), FAR)
        for i, c in enumerate(cands):
            if c[3] and v is not None:
                out[i] = v[0]
        return out

    def done(self, st):
        return st[1] == self.K and st[0] == self.stages[-1][0]

    def heur(self, st):
        v, k, c = st
        hk = self.h[k][v] - (c if k < self.K else 0)
        return float(hk) if np.isfinite(hk) else 1e9

    def candidates(self, st, rng):
        """[(from, to, new_state, is_skill)], skills first, then by cost-to-go."""
        v, k, c = st
        if k < self.K and v == self.stages[k][0] and c > 0:      # inside a skill: committed
            c1 = c + 1
            ns = (v, k + 1, 0) if c1 >= self.stages[k][1] else (v, k, c1)
            return [(v, v, self.advance(*ns), True)]
        out = []
        if k < self.K and v == self.stages[k][0] and self.stages[k][1] > 0:
            ns = (v, k + 1, 0) if self.stages[k][1] == 1 else (v, k, 1)
            out.append((v, v, self.advance(*ns), True))
        moves = [(v, int(u), self.advance(int(u), k, 0), False) for u in self.sp.nbr[v]] + [(v, v, (v, k, 0), False)]
        moves.sort(key=lambda x: (self.heur(x[2]), rng.random()))
        return out + moves


def _edge_samples(sp, cands):
    """Joint configurations along each candidate edge, SUB+1 samples (aligned in time across arms)."""
    Q = sp.rm.Q
    a = Q[[c[0] for c in cands]]
    b = Q[[c[1] for c in cands]]
    u = (np.arange(SUB + 1) / SUB)[None, :, None]
    return (a[:, None] + (b - a)[:, None] * u).reshape(-1, 7)


class HNode:
    __slots__ = ("state", "parent", "U", "C", "stay", "order", "queue", "prio")


class CuArms:
    def __init__(self, geo, agents, seed=0):
        self.geo, self.agents = geo, agents
        self.n = len(agents)
        self.rng = np.random.default_rng(seed)
        self.stats = collections.Counter()

    # ---- GPU conflict table
    def conflict_table(self, U, state):
        t0 = time.perf_counter()
        P, R, NS = [], [], []
        dev = self.geo.dev
        for ag, cands, st in zip(self.agents, U, state):
            Q = _edge_samples(ag.sp, cands)
            Ps = self.geo.spheres(ag.side, Q).reshape(len(cands), SUB + 1, -1, 3)
            V = torch.tensor(ag.view_points(st, cands), dtype=torch.float32, device=dev)
            P.append(torch.cat([Ps, V[:, None].expand(-1, SUB + 1, -1, -1)], 2))
            R.append(torch.cat([self.geo.arm[ag.side]["sr"],
                                torch.tensor(ag.view_radii(st), dtype=torch.float32, device=dev)]))
            NS.append(Ps.shape[2])
        C = {}
        for i in range(self.n):
            for j in range(i + 1, self.n):
                Pa = P[i][:, None].expand(-1, len(U[j]), -1, -1, -1)
                Pb = P[j][None].expand(len(U[i]), -1, -1, -1, -1)
                clr = self.geo.view_clearance(Pa, R[i], Pb, R[j], NS[i], NS[j]).amin(-1)
                M = (clr < ARM_MARGIN).cpu().numpy()
                C[(i, j)], C[(j, i)] = M, M.T
        self.stats["conflict_s"] += time.perf_counter() - t0
        self.stats["conflict_calls"] += 1
        return C

    def _node(self, state, parent):
        h = HNode()
        h.state, h.parent = state, parent
        h.U = [ag.candidates(st, self.rng) for ag, st in zip(self.agents, state)]
        h.C = self.conflict_table(h.U, state)
        h.stay = [next((k for k, c in enumerate(U) if c[1] == c[0]), None) for U in h.U]
        if parent is None:
            h.prio = [self.rng.random() * 1e-3 for _ in range(self.n)]
        else:
            h.prio = [0.0 if (st[1] > ps[1] or ag.done(st)) else p + 1.0
                      for ag, st, ps, p in zip(self.agents, state, parent.state, parent.prio)]
        h.order = sorted(range(self.n), key=lambda i: -h.prio[i])
        h.queue = collections.deque([()])
        return h

    # ---- PIBT with a conflict table
    def _pibt(self, h, i, dec):
        for ci in range(len(h.U[i])):
            if any(h.C[(i, j)][ci, dec[j]] for j in dec):
                continue
            snap = dict(dec)
            dec[i] = ci
            ok = True
            for j in h.order:
                if j in dec or h.stay[j] is None:
                    continue
                if h.C[(i, j)][ci, h.stay[j]] and not self._pibt(h, j, dec):
                    ok = False
                    break
            if ok:
                return True
            dec.clear()
            dec.update(snap)
        return False

    def _successor(self, h, kappa):
        dec = {}
        for i, ci in kappa:
            if any(h.C[(i, j)][ci, dec[j]] for j in dec):
                return None
            dec[i] = ci
        for i in h.order:
            if i not in dec and not self._pibt(h, i, dec):
                return None
        return tuple(h.U[i][dec[i]][2] for i in range(self.n))

    def solve(self, time_limit=5.0):
        """LaCAM (Alg. 1 lines 4-19). Returns the joint state sequence, or None."""
        t0 = time.perf_counter()
        init = tuple(ag.advance(ag.start, 0, 0) for ag in self.agents)
        root = self._node(init, None)
        explored = {init: root}
        S = [root]
        goal = None
        while S and time.perf_counter() - t0 < time_limit:
            h = S[-1]
            if all(ag.done(st) for ag, st in zip(self.agents, h.state)):
                goal = h
                break
            if not h.queue:
                S.pop()
                continue
            kappa = h.queue.popleft()
            if len(kappa) < self.n:
                i = h.order[len(kappa)]
                for ci in range(len(h.U[i])):
                    h.queue.append(kappa + ((i, ci),))
            nxt = self._successor(h, kappa)
            self.stats["expansions"] += 1
            if nxt is None:
                continue
            if nxt in explored:
                S.append(explored[nxt])
            else:
                c = self._node(nxt, h)
                explored[nxt] = c
                S.append(c)
        self.stats["search_s"] = time.perf_counter() - t0
        self.stats["explored"] = len(explored)
        if goal is None:
            return None
        seq = []
        while goal is not None:
            seq.append(goal.state)
            goal = goal.parent
        return seq[::-1]


# ----------------------------------------------------------------------------------------- plans + refinement
class Plan:
    """Per arm: joint configurations per tick (T+1), and dwell windows [(stage, tick_start, tick_end)]."""

    def __init__(self, Q, dwell):
        self.Q, self.dwell = Q, dwell

    @staticmethod
    def from_states(agents, seq):
        Q, dwell = [], []
        for i, ag in enumerate(agents):
            Q.append(np.array([ag.sp.rm.Q[s[i][0]] for s in seq]))
            win, open_ = [], {}
            for t in range(1, len(seq)):
                (v0, k0, c0), (v1, k1, c1) = seq[t - 1][i], seq[t][i]
                in_skill = k0 < ag.K and v0 == ag.stages[k0][0] == v1 and (c1 > c0 or k1 > k0) and ag.stages[k0][1] > 0
                if in_skill:
                    open_.setdefault(k0, t - 1)
                    if k1 > k0:
                        win.append((k0, open_.pop(k0), t))
            dwell.append(win)
        return Plan(Q, dwell)

    def horizon(self):
        return max(len(q) for q in self.Q)

    def padded(self, T=None):
        T = T or self.horizon()
        return [np.r_[q, np.repeat(q[-1:], T - len(q), 0)] for q in self.Q]

    def cost(self, dt):
        comp, dist = [], 0.0
        for q in self.Q:
            mv = np.flatnonzero(np.abs(np.diff(q, axis=0)).max(1) > 1e-9)
            comp.append((mv[-1] + 1 if len(mv) else 0) * dt)
            dist += float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        comp = [max(c, max([e for _, _, e in w], default=0) * dt) for c, w in zip(comp, self.dwell)]
        return COST_W["makespan"] * max(comp) + COST_W["completion"] * sum(comp) + COST_W["distance"] * dist, max(comp)


def _segments(plan, i):
    """Index ranges [a, b] of plan.Q[i] where the arm is free to move (outside dwell windows)."""
    T = len(plan.Q[i]) - 1
    fixed = sorted((s, e) for _, s, e in plan.dwell[i])
    segs, a = [], 0
    for s, e in fixed:
        if s - a >= 2:
            segs.append((a, s))
        a = e
    if T - a >= 2:
        segs.append((a, T))
    return segs


def _shortcut(plan, i, a, b):
    """Straight joint-space line from tick a to tick b for arm i; returns (new Q list, new dwell list) or None."""
    q = plan.Q[i]
    _, n = _chain(q[a], q[b])
    if n > b - a:
        return None
    seg = np.array([q[a] + (q[b] - q[a]) * k / n for k in range(1, n)]).reshape(-1, 7)
    shift = (b - a) - n
    Qi = np.r_[q[:a + 1], seg, q[b:]]
    Q = list(plan.Q)
    Q[i] = Qi
    dw = [list(w) for w in plan.dwell]
    dw[i] = [(k, s - shift if s >= b else s, e - shift if e >= b else e) for k, s, e in plan.dwell[i]]
    return Q, dw


def refine(geo, agents, plan, dt, budget=0.5, batch=96, seed=0):
    """Batched multi-arm shortcutting (Sec. IV-C): single-arm and composite shortcuts checked on the GPU,
    the best improvement applied, repeated until the time budget is spent."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    J, _ = plan.cost(dt)
    rounds = 0
    while time.perf_counter() - t0 < budget:
        rounds += 1
        cands = []
        for _ in range(batch):
            i = int(rng.integers(len(agents)))
            segs = _segments(plan, i)
            if not segs:
                continue
            a0, b0 = segs[int(rng.integers(len(segs)))]
            a, b = sorted(rng.choice(np.arange(a0, b0 + 1), 2, replace=False))
            if b - a < 2:
                continue
            r = _shortcut(plan, i, a, b)
            if r is not None:
                cands.append(([i], [(a, b)], r))
        # composites: one shortcut per arm, applied together
        singles = list(cands)
        for _ in range(batch // 3):
            if len(singles) < 2:
                break
            x, y = rng.choice(len(singles), 2, replace=False)
            (ia, sa, _), (ib, sb, _) = singles[x], singles[y]
            if ia[0] == ib[0]:
                continue
            r1 = _shortcut(plan, ia[0], *sa[0])
            p1 = Plan(*r1)
            r2 = _shortcut(p1, ib[0], *sb[0])
            if r2 is not None:
                cands.append((ia + ib, sa + sb, r2))
        if not cands:
            continue
        # evaluate all candidates in one batch: new segments vs rack, whole horizon arm vs arm
        new_plans = [Plan(*r) for _, _, r in cands]
        Jc = np.array([p.cost(dt)[0] for p in new_plans])
        keep = np.flatnonzero(Jc < J - 1e-6)
        if len(keep) == 0:
            continue
        ok = _batch_valid(geo, agents, [new_plans[k] for k in keep], [cands[k][0] for k in keep],
                          [cands[k][1] for k in keep])
        good = keep[ok]
        if len(good):
            best = good[np.argmin(Jc[good])]
            plan, J = new_plans[best], Jc[best]
    return plan, {"rounds": rounds, "J": J}


def _batch_valid(geo, agents, plans, arms, spans):
    T = max(p.horizon() for p in plans)
    u = (np.arange(SUB) / SUB)[None, :, None]
    env_ok = np.ones(len(plans), bool)
    Ps = {i: [] for i in range(len(agents))}
    for k, p in enumerate(plans):
        Qp = p.padded(T)
        for i in range(len(agents)):
            q = Qp[i]
            fine = np.r_[(q[:-1, None] + (q[1:] - q[:-1])[:, None] * u).reshape(-1, 7), q[-1:]]
            Ps[i].append(fine)
    for k, p in enumerate(plans):
        for i in arms[k]:
            env_ok[k] &= bool((geo.env_clearance(agents[i].side, Ps[i][k]) > ENV_MARGIN).all())
    N = T * SUB - SUB + 1
    S, R, NS = [], [], []
    for i, ag in enumerate(agents):
        Si = geo.spheres(ag.side, np.concatenate(Ps[i])).reshape(len(plans), N, -1, 3)
        V = np.full((len(plans), N, VIEW_K, 3), FAR)
        Rv = np.zeros((len(plans), N, VIEW_K))
        for k, p in enumerate(plans):            # line of sight during each camera dwell
            for st, a, b in p.dwell[i]:
                v = ag.views[st] if st < len(ag.views) else None
                if v is not None:
                    V[k, a * SUB:b * SUB] = v[0]
                    Rv[k, a * SUB:b * SUB] = v[1]
        S.append(torch.cat([Si, torch.tensor(V, dtype=torch.float32, device=geo.dev)], 2))
        r = geo.arm[ag.side]["sr"].expand(len(plans), N, -1)
        R.append(torch.cat([r, torch.tensor(Rv, dtype=torch.float32, device=geo.dev)], 2))
        NS.append(Si.shape[2])
    arm_ok = np.ones(len(plans), bool)
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            clr = torch.stack([geo.view_clearance(S[i][:, t], R[i][:, t], S[j][:, t], R[j][:, t], NS[i], NS[j])
                               for t in range(N)], 1).amin(1)
            arm_ok &= (clr > ARM_MARGIN).cpu().numpy()
    return env_ok & arm_ok


# ----------------------------------------------------------------------------------------- skeletons (scheduler)
def skeletons(options, start, n=6, seed=0):
    """Greedy Hungarian scheduler (as in the paper's RoboBallet experiment): each round assigns at most one
    remaining task to each arm, cost = joint distance from that arm's previous configuration. The first skeleton
    is the plain greedy one; the rest perturb the costs. options[task][side] = joint config or None."""
    rng = np.random.default_rng(seed)
    sides = list(start)
    out, seen = [], set()
    for k in range(n * 3):
        last = {s: np.asarray(start[s]) for s in sides}
        todo = list(options)
        sk = {s: [] for s in sides}
        while todo:
            C = np.full((len(sides), len(todo)), 1e6)
            for a, s in enumerate(sides):
                for b, t in enumerate(todo):
                    q = options[t].get(s)
                    if q is not None:
                        C[a, b] = np.abs(q - last[s]).max() * (1 if k == 0 else rng.uniform(0.6, 1.6))
            r, c = linear_sum_assignment(C)
            took = []
            for a, b in zip(r, c):
                if C[a, b] < 1e5:
                    s, t = sides[a], todo[b]
                    sk[s].append(t)
                    last[s] = options[t][s]
                    took.append(t)
            if not took:
                return out           # some task has no feasible arm
            todo = [t for t in todo if t not in took]
        key = tuple((s, tuple(v)) for s, v in sk.items())
        if key not in seen:
            seen.add(key)
            out.append(sk)
        if len(out) >= n:
            break
    return out
