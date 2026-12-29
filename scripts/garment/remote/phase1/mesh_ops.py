"""Mesh loading, clean-up, axis search and opening of capped boundaries. Works on plain arrays.

Mesh: v (n,3) welded positions, f (m,3) triangles, uv (m,3,2) corner UVs or None, mat (m,) material index.
"""
import os

import bpy
import cv2
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class Mesh:
    def __init__(self, v, f, uv=None, mat=None):
        self.v, self.f = np.asarray(v, float), np.asarray(f, np.int64)
        self.uv = uv
        self.mat = np.zeros(len(self.f), int) if mat is None else mat

    def pick(self, keep):
        """Keep faces; drop unused vertices. Returns the old index of every kept vertex."""
        f = self.f[keep]
        used, inv = np.unique(f, return_inverse=True)
        self.v, self.f, self.mat = self.v[used], inv.reshape(-1, 3), self.mat[keep]
        self.uv = None if self.uv is None else self.uv[keep]
        return used

    def fn(self):
        c = np.cross(self.v[self.f[:, 1]] - self.v[self.f[:, 0]], self.v[self.f[:, 2]] - self.v[self.f[:, 0]])
        a = np.linalg.norm(c, axis=1)
        return c / np.maximum(a, 1e-18)[:, None], a / 2

    def bvh(self):
        return BVHTree.FromPolygons(self.v.tolist(), self.f.tolist())

    def edges(self):
        """Unique edges, faces per edge."""
        e = np.sort(self.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        return np.unique(e, axis=0, return_counts=True)

    def boundary(self):
        e, c = self.edges()
        return e[c == 1]


def vertex_normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def graph(n, e):
    w = np.ones(len(e))
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()


def components(n, e):
    return connected_components(graph(n, e), directed=False)[1]


def face_neighbours(f):
    """Pairs of faces sharing an edge."""
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    face = np.repeat(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, face = e[o], face[o]
    same = (e[1:] == e[:-1]).all(1)
    return np.c_[face[:-1][same], face[1:][same]]


# --- load -------------------------------------------------------------------------------------------------------------
def load(path):
    """Imports into the current (emptied) file. Returns mesh, material list, raw triangle count."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(path)[1].lower()
    p = os.path.abspath(path)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=p)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=p)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=p)
    else:
        raise SystemExit(f"unsupported mesh format: {ext}")
    V, F, U, M, mats, off = [], [], [], [], [], 0
    has_uv = True
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons)]:
        me = o.data
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        w = np.array(o.matrix_world)
        t, l, m = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        me.loop_triangles.foreach_get("loops", l)
        me.loop_triangles.foreach_get("material_index", m)
        t, l = t.reshape(-1, 3), l.reshape(-1, 3)
        if np.linalg.det(w[:3, :3]) < 0:
            t, l = t[:, ::-1], l[:, ::-1]
        V.append(v.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]), F.append(t + off)
        off += len(me.vertices)
        if me.uv_layers:
            uv = np.empty(len(me.loops) * 2, np.float32)
            (me.uv_layers.active or me.uv_layers[0]).uv.foreach_get("vector", uv)
            U.append(uv.reshape(-1, 2)[l])
        else:
            has_uv = False
            U.append(np.zeros((n, 3, 2), np.float32))
        slots = [s.material for s in o.material_slots] or [None]
        M.append(np.minimum(m, len(slots) - 1) + len(mats))
        mats += slots
    if not V:
        raise SystemExit(f"no mesh in {path}")
    mesh = Mesh(np.concatenate(V), np.concatenate(F), np.concatenate(U) if has_uv else None, np.concatenate(M))
    raw = len(mesh.f)
    return clean(mesh), mats, raw


def clean(m):
    """Weld by position, drop degenerate and duplicate faces and floating specks (< 0.05 % of the area)."""
    size = np.ptp(m.v, 0).max()
    _, idx, inv = np.unique(np.round(m.v / (size * 1e-5)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    m.v, m.f = m.v[idx], inv.ravel()[m.f]
    s = np.sort(m.f, 1)
    ok = (s[:, 0] != s[:, 1]) & (s[:, 1] != s[:, 2])
    first = np.zeros(len(s), bool)
    first[np.unique(s, axis=0, return_index=True)[1]] = True
    m.pick(ok & first)
    lab = components(len(m.v), m.edges()[0])[m.f[:, 0]]
    area = np.bincount(lab, m.fn()[1])
    m.pick(area[lab] > 5e-4 * area.sum())
    return m


def to_blender(m, name, uv_name="UVMap"):
    me = bpy.data.meshes.new(name)
    me.from_pydata(m.v.tolist(), [], m.f.tolist())
    if m.uv is not None:
        me.uv_layers.new(name=uv_name).uv.foreach_set("vector", np.asarray(m.uv, np.float32).ravel())
    me.polygons.foreach_set("material_index", m.mat.astype(np.int32))
    me.update()
    return me


def from_blender(me, uv_name=None):
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    t, l, k = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    me.loop_triangles.foreach_get("loops", l)
    me.loop_triangles.foreach_get("material_index", k)
    uvs = {}
    for u in me.uv_layers:
        x = np.empty(len(me.loops) * 2, np.float32)
        u.uv.foreach_get("vector", x)
        uvs[u.name] = x.reshape(-1, 2)[l].reshape(-1, 3, 2)
    return Mesh(v.reshape(-1, 3), t.reshape(-1, 3), uvs.get(uv_name) if uv_name else next(iter(uvs.values()), None), k), uvs


def decimate(me, target, name="dec"):
    """Collapse decimation of a mesh datablock; UV layers are kept. Returns a new datablock."""
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    if n > target:
        d = ob.modifiers.new("d", "DECIMATE")
        d.ratio, d.use_collapse_triangulate = target / n, True
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    return out


def outward(m):
    """Consistent winding (bmesh), then every component faces away from what it encloses."""
    import bmesh
    me = to_blender(m, "tmp")
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    f = np.empty(len(me.polygons) * 3, np.int32)
    me.polygons.foreach_get("vertices", f) if len(me.loops) == len(f) else None
    f = f.reshape(-1, 3)
    bpy.data.meshes.remove(me)
    # recalc only reverses faces: find which, and reverse the corner UVs with them.
    par = lambda a: np.where(np.argmin(a, 1)[:, None] == 0, a, np.where(np.argmin(a, 1)[:, None] == 1, a[:, [1, 2, 0]], a[:, [2, 0, 1]]))
    flip(m, (par(f) != par(m.f)).any(1))
    n, a = m.fn()
    c = m.v[m.f].mean(1)
    tree, rng = m.bvh(), np.random.default_rng(0)
    lab = components(len(m.v), m.edges()[0])[m.f[:, 0]]
    for k in np.unique(lab):
        s = np.flatnonzero(lab == k)
        s = rng.choice(s, 300, p=a[s] / a[s].sum())
        free = [sum(tree.ray_cast(Vector(c[i] + sg * n[i] * 1e-4 * np.ptp(m.v)), Vector(sg * n[i]))[0] is None for i in s) for sg in (1, -1)]
        if free[1] > free[0]:
            flip(m, lab == k)
    return m


def flip(m, sel):
    m.f[sel] = m.f[sel][:, ::-1]
    if m.uv is not None:
        m.uv[sel] = m.uv[sel][:, ::-1]


# --- axes and photo silhouette ----------------------------------------------------------------------------------------
def rotations():
    """The 24 axis-aligned rotations, identity first, ordered by angle."""
    out = []
    for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for s in np.ndindex(2, 2, 2):
            R = np.zeros((3, 3))
            R[range(3), p] = 1 - 2 * np.array(s)
            if np.linalg.det(R) > 0:
                out.append(R)
    return sorted(out, key=lambda R: -np.trace(R))


def silhouette(v, f, size=200):
    """Front view (from -Y): X right, Z up. Height fills the frame."""
    s = size / np.ptp(v[:, 2])
    w = int(np.ceil(np.ptp(v[:, 0]) * s)) + 1
    if w > 6 * size:
        return None
    im = np.zeros((size + 1, w), np.uint8)
    p = np.c_[(v[:, 0] - v[:, 0].min()) * s, (v[:, 2].max() - v[:, 2]) * s]
    for t in np.round(p[f]).astype(np.int32):
        cv2.fillConvexPoly(im, t, 1)
    return im


def view_score(a, photo):
    """Shape agreement after matching the width too: a garment laid flat is wider than the same garment in 3D.

    Width ratios outside 0.64-1.57 cost score; that separates front from side views."""
    r = a.shape[1] / photo.shape[1]
    a = cv2.resize(a, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    p = photo > 0
    return float((a & p).sum() / max((a | p).sum(), 1)) - 0.5 * max(0.0, abs(np.log(r)) - 0.45)


def photo_silhouette(mask_png, size=200):
    m = cv2.imread(mask_png, cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(m > 127)
    m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = size / m.shape[0]
    im = (cv2.resize(m, (round(m.shape[1] * s), size), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # hanger bar, zip slot


def find_axes(m, photo, slot):
    """Rotation that makes the front view look like the photo. Returns R, report."""
    f = m.f[np.random.default_rng(0).permutation(len(m.f))[:40000]]
    scored = []
    for R in rotations():
        s = silhouette(m.v @ R.T, f)
        scored.append((0.0 if s is None else view_score(s, photo), R))
    best = max(s for s, _ in scored)
    cand = [(s, R) for s, R in scored if s > best - 0.03]  # keeps front and back view of the same pose
    rep = {"silhouette_score": round(best, 4), "candidates_within_0.03": len(cand)}
    if slot in ("top", "outer") and len(cand) > 1:
        # The neckline is lower in front: mean height of the top rim of the centre strip, front half against back half.
        def neck(R):
            v = m.v @ R.T
            c, h = (v[:, 0].max() + v[:, 0].min()) / 2, np.ptp(v[:, 2])
            s = v[np.abs(v[:, 0] - c) < 0.06 * h]
            up = s[s[:, 2] > v[:, 2].max() - 0.5 * h]
            y = (up[:, 1].max() + up[:, 1].min()) / 2
            top = lambda q: np.quantile(q[:, 2], 0.98) if len(q) > 5 else -np.inf
            return (top(up[up[:, 1] > y + 0.03 * h]) - top(up[up[:, 1] < y - 0.03 * h])) / h
        d = [neck(R) for _, R in cand]
        rep["neckline_back_minus_front"] = round(float(max(d)), 4)
        if max(d) > 0.01:
            cand = [c for c, x in zip(cand, d) if x > max(d) - 0.005]
            rep["front_from"] = "neckline"
    rep.setdefault("front_from", "smallest rotation from the importer axes")
    s, R = cand[0]  # smallest rotation first
    rep["rotation"] = R.astype(int).tolist()
    return R, rep


# --- double walls -----------------------------------------------------------------------------------------------------
def drop_inner_wall(m, max_wall):
    """Closed thick cloth (outer and inner wall): keep the outer wall. Returns fraction of area with an opposite wall behind."""
    n, a = m.fn()
    c = m.v[m.f].mean(1)
    tree = m.bvh()
    rng = np.random.default_rng(0)
    eps = 1e-4 * np.ptp(m.v)

    def wall(i):
        h = tree.ray_cast(Vector(c[i] - n[i] * eps), Vector(-n[i]), max_wall)
        return h[0] is not None and Vector(n[i]).dot(h[1]) < -0.5
    s = rng.choice(len(c), 2000, p=a / a.sum())
    frac = float(np.mean([wall(i) for i in s]))
    if frac < 0.4:
        return m, frac, 0
    # The inner wall sees other cloth in every direction around its normal; the outer wall sees the outside.
    d = rng.normal(size=(24, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    far = 0.12 * np.ptp(m.v[:, 2])  # arms and lapels nearby do not count as inside
    esc = np.empty(len(c))
    for i in range(len(c)):
        k = d + n[i] * 1.2
        esc[i] = np.mean([(lambda h: h[0] is None or (h[3] < far and Vector(q).dot(h[1]) < 0))(tree.ray_cast(Vector(c[i] + n[i] * eps), Vector(q))) for q in k])
    e = face_neighbours(m.f)
    G = graph(len(m.f), e)
    deg = np.maximum(np.asarray(G.sum(1)).ravel(), 1)
    for _ in range(12):
        esc = 0.5 * esc + 0.5 * (G @ esc) / deg
    keep = esc > 0.5
    lab = components(len(m.f), e[keep[e[:, 0]] == keep[e[:, 1]]])
    area = np.bincount(lab, a)
    keep ^= area[lab] < 0.01 * a.sum()  # islands take the label of their surroundings
    m.pick(keep)
    return m, frac, int((~keep).sum())


# --- open boundaries --------------------------------------------------------------------------------------------------
def rim_loops(m):
    """Boundary loops as (vertex ids, perimeter), longest first."""
    b = m.boundary()
    if not len(b):
        return []
    lab = components(len(m.v), b)
    d = np.linalg.norm(m.v[b[:, 0]] - m.v[b[:, 1]], axis=1)
    return sorted(((np.unique(b[lab[b[:, 0]] == k]), float(d[lab[b[:, 0]] == k].sum())) for k in np.unique(lab[b[:, 0]])), key=lambda x: -x[1])


def open_end(m, inside, axis, radius, reach, area_max, half_width=np.inf):
    """Deletes caps that close the tube end seen from `inside` along `axis`. Returns report. Repeats for stacked caps."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    probes = [inside + r * radius * (np.cos(t) * e1 + np.sin(t) * e2) for r in (0, 0.25, 0.5) for t in np.arange(0, 2 * np.pi, np.pi / 4)][7:]
    rep = {"was_closed": False, "faces_removed": 0, "method": None}
    for attempt in range(6):
        tree = m.bvh()
        hits = [tree.ray_cast(Vector(p), Vector(axis), reach) for p in probes]
        hits = [h[2] for h in hits if h[0] is not None]
        rep["open_ray_fraction"] = round(1 - len(hits) / len(probes), 3)
        if len(hits) <= 0.1 * len(probes):
            break
        rep["was_closed"] = True
        n, a = m.fn()
        seed = np.unique(hits)
        nb = face_neighbours(m.f)
        grown = np.zeros(len(m.f), bool)
        ref = n[seed]
        ref = ref[(ref @ ref.T).sum(1).argmax()]  # most typical hit
        for cone in (0.3, 0.72) if attempt < 4 else ():  # a curved film first, then only its flat part
            ok = np.abs(n @ ref) > cone
            flat = ok[nb].all(1) & (np.abs((n[nb[:, 0]] * n[nb[:, 1]]).sum(1)) > 0.9)
            # Grow through faces whose whole neighbourhood is flat, so a few faces across a jagged crease are no bridge.
            core = np.bincount(nb[flat].ravel(), minlength=len(m.f)) >= 3
            core &= np.bincount(nb[core[nb].all(1)].ravel(), minlength=len(m.f)) >= 2
            lab = components(len(m.f), nb[flat & core[nb].all(1)])
            size = np.bincount(lab)
            near = seed[core[seed]]
            grown = np.isin(lab, lab[near[size[lab[near]] > 20]]) & core
            for _ in range(3):
                x = nb[grown[nb].any(1)]
                grown[x.ravel()] = True
            grown &= np.abs(m.v[m.f][:, :, 0].mean(1) - inside[0]) < half_width  # no wider than the opening in the photo
            if a[grown].sum() <= area_max:
                break
        if not grown.any() or a[grown].sum() > area_max:
            # No clear cap: cut everything beyond the plane through the lowest hit, inside the tube only.
            c = m.v[m.f].mean(1) - inside
            h = c @ axis
            rad = np.linalg.norm(c - h[:, None] * axis, axis=1)
            grown = (h > h[seed].min() - 0.004) & (rad < 1.6 * radius)
            rep["method"] = "plane cut"
        else:
            rep["method"] = rep["method"] or "cap removal"
        rep["faces_removed"] += int(grown.sum())
        keep = ~grown
        lab = components(len(m.f), nb[keep[nb].all(1)])  # crumbs left between cap and cloth
        area = np.bincount(lab, a * keep)
        m.pick(keep & (area[lab] > 2e-3 * a.sum()))
    return rep


def ordered_loops(m):
    """Boundary loops as ordered vertex ids. Faces at pinched rim corners are removed first, so every rim vertex has two rim edges."""
    for _ in range(20):
        b = m.boundary()
        deg = np.bincount(b.ravel(), minlength=len(m.v))
        bad = deg > 2
        if not bad.any():
            break
        m.pick(~bad[m.f].any(1))
    nxt = {}
    for x, y in b:
        nxt.setdefault(x, []).append(y), nxt.setdefault(y, []).append(x)
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            n = [q for q in nxt[cur] if q != prev and q not in seen]
            if not n:
                break
            prev, cur = cur, n[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(np.array(loop))
    return loops


def fill_loops(m, loops, extra=None, blend=0.0):
    """Closes loops (ordered vertex ids) with a soap-film patch as fine as the mesh. extra: new points the loops may refer to.

    blend > 0: the patch and the cloth within that distance are faired together (thin plate), so the patch continues the curvature."""
    from mathutils.geometry import delaunay_2d_cdt
    if not loops:
        return 0
    n0, f0 = len(m.v), len(m.f)
    v = m.v if extra is None else np.concatenate([m.v, extra])
    size = 1.3 * np.median(np.linalg.norm(m.v[m.f[:, 0]] - m.v[m.f[:, 1]], axis=1))
    F, new_v, off = [], [v], len(v)
    free = np.zeros(len(v), bool)
    free[n0:] = True
    for loop in loops:
        # Constrained triangulation in the best plane of the loop, with an even grid of inner points.
        p = v[loop]
        c = p.mean(0)
        q = (p - c) @ np.linalg.svd(p - c, full_matrices=False)[2][:2].T
        h = max(size, np.sqrt(np.prod(np.ptp(q, 0)) / 4000))
        gx, gy = np.meshgrid(np.arange(q[:, 0].min(), q[:, 0].max(), h), np.arange(q[:, 1].min(), q[:, 1].max(), h * 0.866))
        gx[1::2] += h / 2
        g = np.c_[gx.ravel(), gy.ravel()]
        inside = cv2.pointPolygonTest
        poly = np.float32(q).reshape(-1, 1, 2)
        g = g[[inside(poly, (float(x), float(y)), True) > 0.5 * h for x, y in g]] if len(g) else g
        pts = [Vector(x) for x in np.concatenate([q, g.reshape(-1, 2)])]
        out, _, tri, orig, *_ = delaunay_2d_cdt(pts, [], [list(range(len(loop)))], 1, 1e-9)
        ids = []
        for o in orig:
            o = [i for i in o if i < len(loop)]
            if o:
                ids.append(loop[o[0]])
            else:
                ids.append(off)
                off += 1
                new_v.append(c[None])
        t = np.array([[ids[i] for i in f] for f in tri if len(f) == 3], np.int64).reshape(-1, 3)
        F.append(t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])])
    v = np.concatenate(new_v)
    free = np.r_[free, np.ones(len(v) - len(free), bool)]
    F = np.concatenate(F)
    # Soap film: every free vertex is the mean of its neighbours.
    e = np.unique(np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    A = graph(len(v), e)
    L = (diags(np.asarray(A.sum(1)).ravel() + 1e-9) - A).tocsr()  # the tiny term keeps loose points solvable
    i, k = np.flatnonzero(free), np.flatnonzero(~free)
    if len(i):
        v[i] = spsolve(L[i][:, i].tocsc(), 1e-9 * v[i] - (L[i][:, k] @ v[k])).reshape(len(i), 3)
    # Winding follows the neighbours; colour of a patch face = the texel of the nearest old corner.
    from scipy.spatial import cKDTree
    near = cKDTree(m.v[m.f].reshape(-1, 3)).query(v[F].mean(1))[1]
    m.v, m.f = v, np.concatenate([m.f, F])
    m.mat = np.r_[m.mat, m.mat[near // 3]]
    if m.uv is not None:
        m.uv = np.concatenate([m.uv, np.repeat(m.uv.reshape(-1, 2)[near][:, None], 3, 1)])
    if blend:
        rim = np.zeros(len(v), bool)
        rim[np.unique(F)] = True
        d = cKDTree(v[rim]).query(v, distance_upper_bound=blend)[0]
        free = (d < blend) & (np.bincount(m.f.ravel(), minlength=len(v)) > 0)
        free[np.unique(m.boundary())] = False
        A = graph(len(v), m.edges()[0])
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        L = (diags(np.ones(len(v))) - diags(1 / deg) @ A).tocsr()
        Q = (L.T @ L).tocsr()
        i, k = np.flatnonzero(free), np.flatnonzero(~free)
        m.v = v.copy()
        m.v[i] = spsolve((Q[i][:, i] + 1e-9 * diags(np.ones(len(i)))).tocsc(), 1e-9 * v[i] - Q[i][:, k] @ v[k])
    outward(m)
    return len(m.f) - f0


def trim_rims(m, inset):
    """Moves every open edge inwards by inset, along a smoothed distance field: jagged edges become clean curves."""
    b = np.unique(m.boundary())
    if not len(b):
        return
    from scipy.spatial import cKDTree
    phi = cKDTree(m.v[b]).query(m.v)[0]
    e = m.edges()[0]
    A = graph(len(m.v), e)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    size = np.median(np.linalg.norm(m.v[e[:, 0]] - m.v[e[:, 1]], axis=1))
    for _ in range(int((0.8 * inset / size) ** 2) + 3):
        phi = 0.5 * phi + 0.5 * (A @ phi) / deg
    s = phi - inset
    s[np.abs(s) < 0.12 * size] = 0
    q = s[m.f]
    keep, cut = (q >= 0).all(1) & (q > 0).any(1), (q > 0).any(1) & (q < 0).any(1)
    F, U, M, new, index = [m.f[keep]], [m.uv[keep]] if m.uv is not None else None, [m.mat[keep]], [], {}

    def cross(i, j):
        k = (min(i, j), max(i, j))
        if k not in index:
            t = s[i] / (s[i] - s[j])
            index[k] = len(m.v) + len(new)
            new.append(m.v[i] + t * (m.v[j] - m.v[i]))
        return index[k]
    tris, tuv, tm = [], [], []
    for f in np.flatnonzero(cut):
        poly, puv = [], []
        for c in range(3):
            i, j = m.f[f, c], m.f[f, (c + 1) % 3]
            ui, uj = (m.uv[f, c], m.uv[f, (c + 1) % 3]) if U is not None else (0, 0)
            if s[i] >= 0:
                poly.append(i), puv.append(ui)
            if s[i] * s[j] < 0:
                poly.append(cross(i, j)), puv.append(ui + s[i] / (s[i] - s[j]) * (uj - ui))
        for c in range(1, len(poly) - 1):
            tris.append([poly[0], poly[c], poly[c + 1]]), tuv.append([puv[0], puv[c], puv[c + 1]]), tm.append(m.mat[f])
    if tris:
        F.append(np.array(tris)), M.append(np.array(tm))
        if U is not None:
            U.append(np.array(tuv, np.float32))
        m.v = np.concatenate([m.v, np.array(new)])
    m.f, m.mat = np.concatenate(F), np.concatenate(M)
    m.uv = np.concatenate(U) if U is not None else None
    lab = components(len(m.v), m.edges()[0])[m.f[:, 0]]
    area = np.bincount(lab, m.fn()[1])
    m.pick(area[lab] > 5e-3 * area.sum())
    for _ in range(4):  # ears: triangles that hang on by one edge
        e = np.sort(m.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        ear = (cnt[inv.ravel()].reshape(-1, 3) == 1).sum(1) >= 2
        if not ear.any():
            break
        m.pick(~ear)


def fill_small_holes(m, max_perimeter):
    loops = [l for l in ordered_loops(m) if len(l) > 2 and np.linalg.norm(m.v[l] - m.v[np.roll(l, 1)], axis=1).sum() < max_perimeter]
    fill_loops(m, loops)
    return len(loops)


def open_front(m, inner_png, view, xa, yc, H, z1):
    """Lapel opening. Near its tip a film across the V is parallel to the chest, so geometry cannot tell it from cloth: the photo decides.

    Rays from the torso centre to the front, through the opening seen in the photo, must not meet cloth."""
    im = cv2.imread(inner_png, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return {"checked": False}
    im = cv2.erode(cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)), np.ones((9, 9), np.uint8)) > 0
    x0, y0, x1, y1 = view["mask_bbox_px"]
    px, kx = H / (y1 - y0), xa / (view["torso_width_below_armpit"] / 2 * H)  # metres per pixel; 3D torso is narrower than the flat photo

    def seen(x, z):
        c = np.round(x / kx / px + view["axis_x_px"]).astype(int)
        r = np.round((z1 - z) / px + y0).astype(int)
        ok = (c >= 0) & (c < im.shape[1]) & (r >= 0) & (r < im.shape[0])
        return ok & im[np.clip(r, 0, im.shape[0] - 1), np.clip(c, 0, im.shape[1] - 1)]
    rows, cols = np.where(im)
    k = np.random.default_rng(0).permutation(len(rows))[:300]
    x, z = (cols[k] - view["axis_x_px"]) * px * kx, z1 - (rows[k] - y0) * px
    tree = m.bvh()
    closed = np.mean([tree.ray_cast(Vector((a, yc, b)), Vector((0, -1, 0)), 0.5)[0] is not None for a, b in zip(x, z)])
    rep = {"checked": True, "closed_fraction_before": round(float(closed), 3), "faces_removed": 0}
    if closed > 0.1:
        c = m.v[m.f].mean(1)
        gone = (c[:, 1] < yc) & seen(c[:, 0], c[:, 2])
        m.pick(~gone)
        tree = m.bvh()
        rep.update(faces_removed=int(gone.sum()), closed_fraction_after=round(float(np.mean(
            [tree.ray_cast(Vector((a, yc, b)), Vector((0, -1, 0)), 0.5)[0] is not None for a, b in zip(x, z)])), 3))
    return rep


def smooth_rims(m, sigma=0.022, min_len=0.10):
    """Straightens wavy edges: every rim vertex slides within the cloth, across the edge, to the edge curve averaged over sigma metres."""
    from scipy.ndimage import gaussian_filter1d
    worst = 0.0
    for _ in range(2):
        loops = ordered_loops(m)
        onrim = np.zeros(len(m.v), bool)
        onrim[np.unique(m.boundary())] = True
        A = graph(len(m.v), m.edges()[0])
        da = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
        inner = np.asarray(A @ (~onrim).astype(float)).ravel()[:, None]
        # Towards the cloth; a rim vertex without inner neighbours has no such direction and stays.
        into = np.where(inner > 0, (A @ (m.v * ~onrim[:, None])) / np.maximum(inner, 1) - m.v, 0)
        move = np.zeros_like(m.v)
        for l in loops:
            p = m.v[l]
            step = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
            if step.sum() < min_len or step[-1] > 0.02:  # short or not closed
                continue
            s = np.r_[0, np.cumsum(step)]
            n = max(16, int(s[-1] / 0.002))
            g = np.linspace(0, s[-1], n, endpoint=False)
            q = np.stack([np.interp(g, s, np.r_[c, c[:1]]) for c in p.T], 1)
            q = gaussian_filter1d(q, sigma / (s[-1] / n), axis=0, mode="wrap")
            t = np.gradient(np.concatenate([q[-1:], q, q[:1]]), axis=0)[1:-1]
            at = lambda y: np.stack([np.interp(s[:-1], np.r_[g, s[-1]], np.r_[c, c[:1]]) for c in y.T], 1)
            t, q = at(t), at(q)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
            c = into[l] - (into[l] * t).sum(1, keepdims=True) * t
            c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-12
            move[l] = np.clip(((q - p) * c).sum(1, keepdims=True), -0.015, 0.015) * c
        worst = max(worst, float(np.linalg.norm(move, axis=1).max()))
        d = move
        for _ in range(12):
            d = np.where(onrim[:, None], move, 0.88 * (A @ d) / da)
        m.v = m.v + d
    return worst
