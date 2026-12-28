"""Track B geometry: MHR rig constants, mesh clipping, neck stitching, body measurements. numpy + scipy only.

Units are metres in the Blender frame: +Z up, subject faces -Y, subject-left is +X.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, cKDTree

# MHR v1 skeleton (127 joints), indices checked against the public rig in tests/test_track_b_units.py.
J = {"pelvis": 1, "l_hip": 2, "l_knee": 3, "l_ankle": 4, "r_hip": 18, "r_knee": 19, "r_ankle": 20,
     "spine0": 34, "spine1": 35, "spine2": 36, "spine3": 37, "r_shoulder": 39, "r_elbow": 40, "r_wrist": 42,
     "l_shoulder": 75, "l_elbow": 76, "l_wrist": 78, "neck": 110, "head": 113}
# mhr_model_params: 0-5 root, 6-129 joint angles, 130-135 "flexible" bone lengths, 136-203 scales.
N_PARAMS, BONE_LENGTH_START = 204, 130
P = {"r_uparm_twist": 33, "r_uparm_ry": 34, "r_uparm_rz": 35, "r_elbow_bend": 36,
     "l_uparm_twist": 43, "l_uparm_ry": 44, "l_uparm_rz": 45, "l_elbow_bend": 46}
# Per leg: hip twist, hip abduction, hip flexion, knee, foot yaw, pitch, roll. Foot joints: ankle base, subtalar, ball.
LEG = {"r": (50, 51, 52, 53, 54, 55, 126), "l": (59, 60, 61, 62, 63, 64, 122)}
FOOT = {"l": (5, 6, 8), "r": (21, 22, 24)}


def mhr_to_blender(p):
    """MHR model space (+Y up, facing +Z) -> Blender asset space (+Z up, facing -Y)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- canonical pose

def canonical_pose_params(predicted):
    """Drop root motion and all joint angles; keep what describes the body: bone lengths and scales."""
    out = np.asarray(predicted, np.float64).reshape(-1).copy()
    if out.shape != (N_PARAMS,):
        raise ValueError(f"expected {N_PARAMS} MHR parameters, got {out.shape}")
    out[:BONE_LENGTH_START] = 0
    return out


def solve_apose_params(params, joints_fn, abduction_deg=38.0, elbow_flex_deg=12.0, leg_deg=2.6, leg_back_deg=2.0):
    """Upper arms abducted by abduction_deg in the frontal plane; straight legs leg_deg from vertical, flat feet.

    With all angles at zero MHR spreads its legs by about 7 degrees and leans the thighs back, so legs are solved too:
    hip -> ankle points leg_deg outwards and leg_back_deg backwards (relaxed standing), the knee lies on that line in
    side view, and the foot keeps the orientation it has in the rig's rest pose, where the sole is flat.

    joints_fn(params) returns the 127 joints in the Blender frame. Each side is solved on its own.
    """
    from scipy.optimize import least_squares
    a, f = np.radians([abduction_deg, elbow_flex_deg])
    params = np.array(params, np.float64)
    for side, sx in (("r", -1.0), ("l", 1.0)):
        idx = [P[f"{side}_{n}"] for n in ("uparm_ry", "uparm_rz", "uparm_twist", "elbow_bend")]
        upper = np.array([sx * np.sin(a), 0, -np.cos(a)])
        fore = np.cos(f) * upper + np.sin(f) * np.array([0, -1.0, 0])  # slight natural bend to the front

        def residual(x):
            q = params.copy()
            q[idx] = x
            j = joints_fn(q)
            s, e, w = (j[J[f"{side}_{n}"]] for n in ("shoulder", "elbow", "wrist"))
            return np.concatenate([_unit(e - s) - upper, _unit(w - e) - fore, 2e-3 * x])

        def jacobian(x):  # absolute step: scipy's relative one collapses to 1e-8 at x = 0, below float32 noise
            return np.stack([(residual(x + d) - residual(x - d)) / 0.02 for d in np.eye(4) * 0.01], 1)
        params[idx] = least_squares(residual, np.zeros(4), jac=jacobian, max_nfev=20).x
    rest = joints_fn(params)
    for side, sx in (("r", -1.0), ("l", 1.0)):
        idx, (f0, f1, f2) = list(LEG[side]), FOOT[side]
        leg = _unit(np.array([sx * np.tan(np.radians(leg_deg)), np.tan(np.radians(leg_back_deg)), -1.0]))
        foot = lambda j: np.concatenate([_unit(j[f1] - j[f0]), _unit(j[f2] - j[f0])])

        def leg_residual(x):
            q = params.copy()
            q[idx] = x
            j = joints_fn(q)
            h, k, a_ = (j[J[f"{side}_{n}"]] for n in ("hip", "knee", "ankle"))
            along = _unit(a_ - h)
            bend = _unit(k - h)[1] - along[1]
            return np.concatenate([along - leg, [bend], foot(j) - foot(rest), 2e-3 * x])

        def leg_jacobian(x):
            return np.stack([(leg_residual(x + d) - leg_residual(x - d)) / 0.02 for d in np.eye(7) * 0.01], 1)
        params[idx] = least_squares(leg_residual, np.zeros(7), jac=leg_jacobian, max_nfev=30).x
    return params


def ground_and_centre(verts, joints):
    """Pelvis on the Z axis, lowest vertex on Z = 0."""
    t = np.array([-joints[J["pelvis"], 0], -joints[J["pelvis"], 1], -verts[:, 2].min()])
    return verts + t, joints + t


def apose_metrics(verts, joints):
    j = {k: joints[i] for k, i in J.items()}
    out = {}
    for s in "lr":
        d = _unit(j[f"{s}_elbow"] - j[f"{s}_shoulder"])
        out[f"{s}_arm_abduction_deg"] = float(np.degrees(np.arctan2(abs(d[0]), -d[2])))
        out[f"{s}_arm_forward_deg"] = float(np.degrees(np.arcsin(np.clip(-d[1], -1, 1))))
        fa = _unit(j[f"{s}_wrist"] - j[f"{s}_elbow"])
        out[f"{s}_elbow_flex_deg"] = float(np.degrees(np.arccos(np.clip(d @ fa, -1, 1))))
        leg = _unit(j[f"{s}_ankle"] - j[f"{s}_hip"])
        thigh = _unit(j[f"{s}_knee"] - j[f"{s}_hip"])
        out[f"{s}_leg_abduction_deg"] = float(np.degrees(np.arctan2(leg[0] * (1 if s == "l" else -1), -leg[2])))
        out[f"{s}_leg_back_deg"] = float(np.degrees(np.arctan2(leg[1], -leg[2])))
        out[f"{s}_thigh_back_deg"] = float(np.degrees(np.arctan2(thigh[1], -thigh[2])))
        foot = verts[np.linalg.norm(verts[:, :2] - j[f"{s}_ankle"][:2], axis=1) < 0.15]
        out[f"{s}_foot_lowest_mm"] = float(foot[:, 2].min() * 1000) if len(foot) else None
    up = _unit(j["neck"] - j["pelvis"])
    out["spine_lateral_tilt_deg"] = float(np.degrees(np.arctan2(up[0], up[2])))
    out["spine_sagittal_tilt_deg"] = float(np.degrees(np.arctan2(-up[1], up[2])))
    mirror = lambda p: p * [-1, 1, 1]
    out["ankle_spacing_cm"] = float(100 * np.linalg.norm(j["l_ankle"] - j["r_ankle"]))
    out["max_left_right_joint_asymmetry_mm"] = float(1000 * max(
        np.linalg.norm(j[f"l_{n}"] - mirror(j[f"r_{n}"])) for n in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")))
    hips = j["l_hip"] - j["r_hip"]
    out["facing_yaw_error_deg"] = float(np.degrees(np.arctan2(hips[1], hips[0])))
    out["ground_z_mm"] = float(verts[:, 2].min() * 1000)
    return out


# ---------------------------------------------------------------- polygons

def triangulate(polys):
    return np.array([(p[0], p[i], p[i + 1]) for p in polys for i in range(1, len(p) - 1)], np.int64)


def poly_edges(polys):
    return np.array([(p[i], p[(i + 1) % len(p)]) for p in polys for i in range(len(p))], np.int64)


def vertex_components(n, polys):
    e = poly_edges(polys)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]


def boundary_edges(polys):
    """Directed edges that belong to exactly one polygon."""
    e = poly_edges(polys)
    _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def ordered_loops(edges):
    nxt = {}
    for a, b in edges:
        if int(a) in nxt:
            raise ValueError("boundary is not a simple loop")
        nxt[int(a)] = int(b)
    loops = []
    while nxt:
        start, cur = next(iter(nxt)), None
        loop, cur = [start], nxt.pop(start)
        while cur != start:
            loop.append(cur)
            if cur not in nxt:
                raise ValueError("boundary loop is open")
            cur = nxt.pop(cur)
        loops.append(loop)
    return loops


def clip_mesh(verts, polys, corner_uv, origin, normal, snap=0.0):
    """Keep the side with (p - origin).normal >= 0. Cut polygons get new vertices exactly on the plane.

    Vertices closer than `snap` are first moved onto the plane, which avoids sliver faces.
    Returns verts, polys, corner_uv (list per polygon) and old_index (-1 for new vertices).
    """
    v = np.array(verts, np.float64)
    normal = _unit(np.asarray(normal, float))
    s = (v - origin) @ normal
    near = np.abs(s) <= max(snap, 1e-9)
    v[near] -= s[near, None] * normal
    s[near] = 0
    new_v, cuts, out_p, out_uv = [], {}, [], []

    def cut(a, b):
        key = (min(a, b), max(a, b))
        if key not in cuts:
            i, j = key
            t = s[i] / (s[i] - s[j])
            cuts[key] = len(v) + len(new_v)
            new_v.append(v[i] + t * (v[j] - v[i]))
        return cuts[key]

    for p, uv in zip(polys, corner_uv):
        d = s[p]
        if (d >= 0).all():
            if (d > 0).any():
                out_p.append(list(map(int, p)))
                out_uv.append(np.asarray(uv, float))
            continue
        if (d <= 0).all():
            continue
        q, quv = [], []
        for k in range(len(p)):
            a, b = int(p[k]), int(p[(k + 1) % len(p)])
            ua, ub = np.asarray(uv[k], float), np.asarray(uv[(k + 1) % len(p)], float)
            if s[a] >= 0:
                q.append(a)
                quv.append(ua)
            if s[a] * s[b] < 0:
                q.append(cut(a, b))
                quv.append(ua + s[a] / (s[a] - s[b]) * (ub - ua))
        if len(q) >= 3:
            out_p.append(q)
            out_uv.append(np.array(quv))
    allv = np.concatenate([v, np.array(new_v).reshape(-1, 3)])
    old = np.concatenate([np.arange(len(v)), np.full(len(new_v), -1)])
    used, inv = np.unique(np.concatenate([np.asarray(p) for p in out_p]), return_inverse=True)
    pos, res = 0, []
    for p in out_p:
        res.append(inv[pos:pos + len(p)].tolist())
        pos += len(p)
    return allv[used], res, out_uv, old[used]


def keep_faces(verts, polys, corner_uv, vert_mask, *per_vertex):
    """Drop polygons that touch a vertex outside vert_mask, then unused vertices."""
    sel = [i for i, p in enumerate(polys) if vert_mask[p].all()]
    used = np.unique(np.concatenate([polys[i] for i in sel]))
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    return (verts[used], [remap[polys[i]].tolist() for i in sel], [corner_uv[i] for i in sel],
            *[x[used] for x in per_vertex])


def section(verts, tris, origin, normal):
    """Plane section as a list of (N,3) point sets, one per connected curve."""
    s = (verts - origin) @ _unit(np.asarray(normal, float))
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    pos = s > 0
    cr = tris[(pos[tris].sum(1) % 3) != 0]
    if not len(cr):
        return []
    keys = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        hit = pos[cr[:, a]] != pos[cr[:, b]]
        keys.append(np.where(hit[:, None], np.sort(cr[:, [a, b]], 1), -1))
    k = np.stack(keys, 1)
    seg = k[k[..., 0] >= 0].reshape(-1, 2, 2)
    uniq, inv = np.unique(seg.reshape(-1, 2), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 2)
    t = s[uniq[:, 0]] / (s[uniq[:, 0]] - s[uniq[:, 1]])
    pts = verts[uniq[:, 0]] + t[:, None] * (verts[uniq[:, 1]] - verts[uniq[:, 0]])
    n, lab = connected_components(coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(uniq),) * 2),
                                  directed=False)
    return [pts[lab == i] for i in range(n)]


def plane_axes(normal):
    n = _unit(np.asarray(normal, float))
    ref = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(ref - (ref @ n) * n)
    return u, np.cross(n, u), n


def hull_perimeter(points, normal):
    """Tape-measure length: perimeter of the convex hull inside the plane, plus the hull centroid."""
    u, w, _ = plane_axes(normal)
    q = np.stack([points @ u, points @ w], 1)
    h = q[ConvexHull(q).vertices]
    r = np.roll(h, -1, 0)
    cross = h[:, 0] * r[:, 1] - r[:, 0] * h[:, 1]
    c2 = ((h + r) * cross[:, None]).sum(0) / (3 * cross.sum())
    d = np.mean(points @ _unit(np.asarray(normal, float)))
    return float(np.linalg.norm(r - h, axis=1).sum()), c2[0] * u + c2[1] * w + d * _unit(np.asarray(normal, float))


# ---------------------------------------------------------------- neck

def collar_normal(tilt_deg):
    """Normal of a collar plane that is lower at the throat (-Y) than at the nape."""
    t = np.radians(tilt_deg)
    return np.array([0.0, -np.sin(t), np.cos(t)])


def neck_waist(verts, polys, z_range, y0, tilt_deg=25.0, step=0.002):
    """Narrowest collar section between two heights: the landmark both necks share."""
    n, tris = collar_normal(tilt_deg), triangulate(polys)
    best = None
    for z in np.arange(z_range[0], z_range[1] + 1e-9, step):
        loops = [l for l in section(verts, tris, np.array([0, y0, z]), n) if len(l) > 8]
        if not loops:
            continue
        per, centre = max((hull_perimeter(l, n) for l in loops), key=lambda x: x[0])
        if best is None or per < best["perimeter_m"]:
            best = {"perimeter_m": per, "centre": centre, "z": float(z)}
    if best is None:
        raise ValueError("no neck section found")
    best["at_range_limit"] = bool(min(abs(best["z"] - z_range[0]), abs(best["z"] - z_range[1])) < step * 0.5)
    return best


class NeckFrame:
    """Cylinder coordinates around the neck: angle, radius, signed height above the collar plane."""

    def __init__(self, origin, normal):
        self.o = np.asarray(origin, float)
        self.u, self.w, self.n = plane_axes(normal)

    def split(self, p):
        d = p - self.o
        x, y = d @ self.u, d @ self.w
        return np.arctan2(y, x), np.hypot(x, y), d @ self.n

    def radial(self, theta):
        return np.cos(theta)[:, None] * self.u + np.sin(theta)[:, None] * self.w

    def profile(self, ring):
        """Periodic radius(angle) of a ring; the ring must be star shaped around the origin."""
        th, r, _ = self.split(ring)
        o = np.argsort(th)
        th, r = th[o], r[o]
        th, r = np.concatenate([th - 2 * np.pi, th, th + 2 * np.pi]), np.tile(r, 3)
        return lambda q: np.interp(q, th, r)

    def is_star(self, ring_in_order):
        th = self.split(ring_in_order)[0]
        d = (np.diff(np.append(th, th[0])) + np.pi) % (2 * np.pi) - np.pi
        return bool(max((d > 0).mean(), (d < 0).mean()) > 0.999)


def bridge(lower, upper, theta):
    """Triangles between two closed rings (vertex index lists), advancing by angle. Outward facing."""
    def ccw(loop):
        th = theta[loop]
        d = (np.diff(np.append(th, th[0])) + np.pi) % (2 * np.pi) - np.pi
        loop = list(loop) if d.sum() > 0 else list(loop)[::-1]
        k = int(np.argmin(theta[loop]))
        loop = loop[k:] + loop[:k]
        return loop, np.append(theta[loop], theta[loop[0]] + 2 * np.pi)
    a, ta = ccw(lower)
    b, tb = ccw(upper)
    i = j = 0
    out = []
    while i < len(a) or j < len(b):
        ai, bj = a[i % len(a)], b[j % len(b)]
        if j == len(b) or (i < len(a) and ta[i + 1] + ta[i] <= tb[j + 1] + tb[j]):
            out.append([ai, a[(i + 1) % len(a)], bj])
            i += 1
        else:
            out.append([ai, b[(j + 1) % len(b)], bj])
            j += 1
    return out


def fair(verts, polys, free, stiffness):
    """Thin-plate smoothing of the free vertices. stiffness (per vertex) pulls towards the start position."""
    e = np.unique(np.sort(poly_edges(polys), 1), axis=0)
    e = e[free[e].any(1)]
    grow = np.zeros(len(verts), bool)  # one more ring, so that the smoothing sees the slope of the fixed surface
    grow[e.ravel()] = True
    e = np.unique(np.sort(poly_edges(polys), 1), axis=0)
    e = e[grow[e].any(1)]
    w = 1 / np.maximum(np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1), 1e-5)
    n = len(verts)
    a = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                   shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(a.sum(1)).ravel(), 1e-12)
    lap = (diags(1 / deg) @ a - diags((deg > 1e-9).astype(float))).tocsr()[np.where(grow)[0]]
    m = (lap.T @ lap + diags(np.where(free, stiffness, 0))).tocsr()
    i, f = np.where(free)[0], np.where(~free)[0]
    rhs = stiffness[i, None] * verts[i] - m[i][:, f] @ verts[f]
    out = verts.copy()
    sol = spsolve(m[i][:, i].tocsc(), rhs)
    out[i] = sol.reshape(len(i), 3)
    return out


def closest_on_mesh(points, verts, tris, k=48, tree=None):
    """Closest triangle, barycentrics and distance (k nearest centroids are tested exactly; 16 missed
    long triangles by up to 0.24 mm on the MHR mesh)."""
    tree = tree or cKDTree(verts[tris].mean(1))
    k = min(k, len(tris))
    cand = tree.query(points, k)[1].reshape(len(points), k)
    a, b, c = (verts[tris[cand, i]] for i in range(3))
    p = points[:, None]
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: (x * y).sum(-1)
    d00, d01, d11, d20, d21 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-24)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    best = np.stack([1 - v - w, v, w], -1)
    inside = (best >= 0).all(-1)
    q = (best[..., None] * np.stack([a, b, c], -2)).sum(-2)
    dist = np.where(inside, np.linalg.norm(q - p, axis=-1), np.inf)
    for i0, i1, s, t in ((0, 1, a, b), (1, 2, b, c), (2, 0, c, a)):
        l = np.clip(dot(p - s, t - s) / np.maximum(dot(t - s, t - s), 1e-24), 0, 1)
        d = np.linalg.norm(s + l[..., None] * (t - s) - p, axis=-1)
        m = d < dist
        bary = np.zeros_like(best)
        bary[..., i0], bary[..., i1] = 1 - l, l
        best[m], dist[m] = bary[m], d[m]
    r, j = np.arange(len(points)), dist.argmin(1)
    return cand[r, j], best[r, j], dist[r, j]


def _affine_uv(p, tri_xyz, tri_uv):
    """UV of p, extrapolated linearly from one triangle."""
    ab, ac = tri_xyz[1] - tri_xyz[0], tri_xyz[2] - tri_xyz[0]
    sol = np.linalg.lstsq(np.stack([ab, ac], 1), p - tri_xyz[0], rcond=None)[0]
    return tri_uv[0] + sol[0] * (tri_uv[1] - tri_uv[0]) + sol[1] * (tri_uv[2] - tri_uv[0])


def dihedral_deg(verts, polys, vert_sel):
    """Angle between the normals of neighbouring faces, for interior edges with both ends in vert_sel."""
    tris = triangulate(polys)
    nrm = _unit(np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]]))
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    f = np.tile(np.arange(len(tris)), 3)
    m = vert_sel[e].all(1)
    e, f = e[m], f[m]
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, f = e[o], f[o]
    same = (e[1:] == e[:-1]).all(1)
    return np.degrees(np.arccos(np.clip((nrm[f[:-1][same]] * nrm[f[1:][same]]).sum(1), -1, 1)))


def stitch_neck(head, body, eye_z_head, eye_z_body, tilt_deg=25.0, strip=0.005, head_band=0.030, body_band=0.070,
                head_weight=0.6):
    """Mount the head on the body with one closed, welded surface.

    head / body: dicts with verts, polys (list), uv (list per polygon). The head is only translated; its
    vertices more than head_band above the collar plane keep their exact shape.
    Returns a mesh dict (verts, polys, uv, part per polygon: 0 body, 1 head) and metrics.
    """
    n = collar_normal(tilt_deg)
    hv, bv = np.asarray(head["verts"], float), np.asarray(body["verts"], float)
    hw = neck_waist(hv, head["polys"], (eye_z_head - 0.165, eye_z_head - 0.09), 0.0, tilt_deg)
    bw = neck_waist(bv, body["polys"], (eye_z_body - 0.165, eye_z_body - 0.075), 0.0, tilt_deg)
    shift = bw["centre"] - hw["centre"]
    hv = hv + shift
    fr = NeckFrame(bw["centre"], n)

    bv0, body_tris = bv, triangulate(body["polys"])
    body_tri_uv = np.concatenate([[(u[0], u[i], u[i + 1]) for i in range(1, len(u) - 1)] for u in body["uv"]])
    H, hp, huv, hold = clip_mesh(hv, head["polys"], head["uv"], fr.o, n, snap=0.0015)
    B, bp, buv, _ = clip_mesh(bv, body["polys"], body["uv"], fr.o - strip * n, -n, snap=0.0015)
    lab = vertex_components(len(B), bp)
    B, bp, buv = keep_faces(B, bp, buv, lab == lab[B[:, 2].argmin()])
    # Loose eyes, teeth and tongue are separate components above the collar and stay.

    def ring(verts, polys, level):
        e = boundary_edges(polys)
        on = np.abs((verts - fr.o) @ n - level) < 1e-6
        loops = [l for l in ordered_loops(e[on[e].all(1)]) if len(l) > 8]
        if len(loops) != 1:
            raise ValueError(f"expected one neck ring, found {len(loops)}")
        if not fr.is_star(verts[loops[0]]):
            raise ValueError("neck ring folds back on itself")
        return loops[0]
    hr, br = ring(H, hp, 0.0), ring(B, bp, -strip)
    rh, rb = fr.profile(H[hr]), fr.profile(B[br])
    grid = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    mismatch = rh(grid) - rb(grid)
    target = lambda t: head_weight * rh(t) + (1 - head_weight) * rb(t)

    def warp(verts, prof, band, sign, level):
        th, r, s = fr.split(verts)
        fall = 1 - _smooth01((s - level) * sign / band)
        fall *= 1 - _smooth01((r / prof(th) - 1.15) / 0.6)
        return verts + ((target(th) - prof(th)) * fall)[:, None] * fr.radial(th)
    H1, B1 = warp(H, rh, head_band, 1, 0.0), warp(B, rb, body_band, -1, -strip)

    verts = np.concatenate([B1, H1])
    nb = len(B1)
    hp = [[i + nb for i in p] for p in hp]
    up = [i + nb for i in hr]
    theta, radius, height = fr.split(verts)
    strip_p = bridge(br, up, theta)
    # Strip UVs continue the body's own chart (the part of the MHR neck that was cut away).
    flat = verts.copy()
    flat[br] = B[br]
    flat[up] = fr.o + rb(theta[up])[:, None] * fr.radial(theta[up])
    near = closest_on_mesh(np.array([flat[p].mean(0) for p in strip_p]), bv0, body_tris)[0]
    strip_uv = [np.array([_affine_uv(flat[i], bv0[body_tris[t]], body_tri_uv[t]) for i in p])
                for p, t in zip(strip_p, near)]
    polys = bp + strip_p + hp
    uv = buv + strip_uv + huv
    part = np.concatenate([np.zeros(len(bp) + len(strip_p), int), np.ones(len(hp), int)])

    lab = vertex_components(len(verts), polys)
    band = np.where(height >= 0, height / head_band, -height / body_band)
    free = (band < 1) & (radius < 1.6 * target(theta)) & (lab == lab[up[0]])
    free[boundary_edges(polys).ravel()] = False
    before = dihedral_deg(verts, polys, free)
    out = fair(verts, polys, free, 1e-3 + 3.0 * np.clip(band, 0, 1) ** 3)

    tri = triangulate(polys)
    open_e = boundary_edges(polys)
    ring_h = height[open_e].mean(1) if len(open_e) else np.zeros(0)
    near_seam = (np.abs(ring_h) < 0.03) & (lab[open_e[:, 0]] == lab[up[0]]) if len(open_e) else np.zeros(0, bool)
    after = dihedral_deg(out, polys, free)
    kept = hold >= 0
    moved = np.linalg.norm(out[nb:][kept] - hv[hold[kept]], axis=1) * 1000
    above = height[nb:][kept] > head_band
    connected = bool(lab[br[0]] == lab[up[0]])
    metrics = {
        "method": "collar cut at the narrowest neck section, radial blend, welded strip, thin-plate fairing",
        "collar_tilt_deg": tilt_deg, "seam_centre_m": fr.o.round(5).tolist(),
        "head_scale": 1.0, "head_rotation_deg": 0.0, "head_translation_m": shift.round(5).tolist(),
        "head_neck_circumference_cm": round(hw["perimeter_m"] * 100, 2),
        "body_neck_circumference_cm": round(bw["perimeter_m"] * 100, 2),
        "waist_search_at_limit": {"head": hw["at_range_limit"], "body": bw["at_range_limit"]},
        "eye_height_head_minus_mhr_mm": round(float(eye_z_head + shift[2] - eye_z_body) * 1000, 2),
        "raw_ring_mismatch_mm": {"max": round(float(np.abs(mismatch).max() * 1000), 2),
                                 "mean": round(float(np.abs(mismatch).mean() * 1000), 2)},
        "welded_strip_height_mm": strip * 1000,
        "open_edges_at_seam": int(near_seam.sum()),
        # One connected surface without open edges has no gap; anything else is reported as unknown, never as 0.
        "neck_seam_gap_mm": 0.0 if connected and not near_seam.any() else None,
        "band_dihedral_deg": {"before_p95": round(float(np.percentile(before, 95)), 2),
                              "after_p95": round(float(np.percentile(after, 95)), 2),
                              "after_max": round(float(after.max()), 2)},
        "head_vertices_kept_exact": int((above & (moved < 1e-3)).sum()), "head_vertices_above_band": int(above.sum()),
        "max_move_above_band_mm": round(float(moved[above].max()), 6),
        "max_move_in_head_band_mm": round(float(moved[~above].max(initial=0)), 2),
        "degenerate_triangles": int((np.linalg.norm(np.cross(out[tri[:, 1]] - out[tri[:, 0]],
                                                             out[tri[:, 2]] - out[tri[:, 0]]), axis=1) < 1e-12).sum()),
    }
    mesh = {"verts": out, "polys": polys, "uv": uv, "part": part, "head_vertex_start": nb, "head_ring": np.array(up),
            "frame": fr}
    return mesh, metrics


# ---------------------------------------------------------------- measurements

def signed_volume(verts, tris):
    a, b, c = (verts[tris[:, i]] for i in range(3))
    return float((a * np.cross(b, c)).sum() / 6)


def volume_below(verts, tris, origin, normal):
    """Volume of the part of a closed mesh on the negative side of a plane (the cut is capped)."""
    n = _unit(np.asarray(normal, float))
    v, p, _, _ = clip_mesh(verts - origin, tris, np.zeros((len(tris), 3, 2)), np.zeros(3), -n)
    # The origin lies on the cut plane, so the missing cap contributes nothing to the signed volume.
    return signed_volume(v, triangulate(p))


def body_measurements(verts, joints, tris, arm_mask, collar=None):
    """Tape-style measures in cm / litres of an A-posed MHR body. arm_mask: vertices moved by the arms."""
    j = {k: joints[i] for k, i in J.items()}
    up = np.array([0, 0, 1.0])
    torso = tris[~arm_mask[tris].any(1)]

    def girth(z, pick):
        loops = [l for l in section(verts, torso, np.array([0, 0, z]), up) if len(l) > 5]
        got = [hull_perimeter(l, up) for l in loops]
        return pick(got) * 100 if got else np.nan
    trunk = lambda got: max(p for p, _ in got)
    chest = girth(j["spine2"][2] + 0.43 * (j["spine3"][2] - j["spine2"][2]), trunk)
    zs = np.linspace(j["spine0"][2], j["spine2"][2], 24)
    waist = np.array([girth(z, trunk) for z in zs])
    hz = j["l_hip"][2]
    hips = np.array([girth(z, trunk) for z in np.linspace(hz - 0.10, hz + 0.05, 24)])

    def thigh(side):
        z = j[f"{side}_hip"][2] + 0.35 * (j[f"{side}_knee"][2] - j[f"{side}_hip"][2])
        sign = 1 if side == "l" else -1
        return girth(z, lambda got: max((p for p, c in got if c[0] * sign > 0.02), default=np.nan))
    out = {"height_cm": np.ptp(verts[:, 2]) * 100,
           "shoulder_width_cm": np.linalg.norm(j["l_shoulder"] - j["r_shoulder"]) * 100,
           "chest_circumference_cm": chest, "waist_circumference_cm": np.nanmin(waist),
           "hip_circumference_cm": np.nanmax(hips), "thigh_circumference_cm": np.mean([thigh("l"), thigh("r")]),
           "total_volume_liters": signed_volume(verts, tris) * 1000}
    if collar is not None:
        out["volume_below_neck_liters"] = volume_below(verts, tris, *collar) * 1000
    return {k: round(float(x), 3) for k, x in out.items()}


def sample_surface(verts, tris, n, seed=0):
    rng = np.random.default_rng(seed)
    t = verts[tris]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    f = rng.choice(len(tris), n, p=area / area.sum())
    r = np.sqrt(rng.random(n))
    q = rng.random(n)
    return ((1 - r)[:, None] * t[f, 0] + (r * (1 - q))[:, None] * t[f, 1] + (r * q)[:, None] * t[f, 2])


def surface_distance(va, vb, tris, sel=None, n=40000):
    """Symmetric point-to-surface distances in mm between two meshes with the same triangles."""
    t = tris if sel is None else tris[sel]
    ab = closest_on_mesh(sample_surface(va, t, n, 0), vb, t)[2]
    ba = closest_on_mesh(sample_surface(vb, t, n, 1), va, t)[2]
    d = np.concatenate([ab, ba]) * 1000
    return {"chamfer_distance_mm": round(float((ab.mean() + ba.mean()) / 2 * 1000), 3),
            "hausdorff_p95_mm": round(float(np.percentile(d, 95)), 3), "hausdorff_max_mm": round(float(d.max()), 3)}
