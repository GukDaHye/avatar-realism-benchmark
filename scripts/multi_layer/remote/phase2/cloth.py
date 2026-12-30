"""Static XPBD settle of one welded garment over frozen colliders, in NVIDIA Warp (warp-lang, Apache-2.0). No warp.sim.

Per substep: predict (gravity, air drag), particle self-repulsion, then Gauss-Seidel sweeps over graph-coloured edge-length and
dihedral constraints, with contact and friction against every collider (body first, then the garments worn below).
Derived from the Part 3 Track C solver; new here: several colliders with winding-number signs, pressed fold angles, height holds.
"""
import numpy as np
import warp as wp

import grid as gr

CONTACT = 0.0042   # m, cloth to skin
LAYER = 0.0035     # m, cloth to the outer face of the garment below
SELF_R = 0.0062    # m, cloth to cloth
FPS = 24


def colour(cons, n):
    """Greedy colouring: no two constraints of one colour share a vertex. Returns the order and the colour offsets."""
    used, col = [0] * n, np.empty(len(cons), int)
    for i, c in enumerate(cons.tolist()):
        b = 0
        for k in c:
            b |= used[k]
        x = (~b & (b + 1)).bit_length() - 1
        col[i] = x
        for k in c:
            used[k] |= 1 << x
    return np.argsort(col, kind="stable"), np.r_[0, np.cumsum(np.bincount(col))]


def dihedrals(T):
    """(edge a, edge b, opposite c, opposite d) of every interior edge."""
    d = {}
    for t in T.tolist():
        for k in range(3):
            d[(t[k], t[(k + 1) % 3])] = t[(k + 2) % 3]
    return np.array([(a, b, c, d[(b, a)]) for (a, b), c in d.items() if a < b and (b, a) in d])


@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), par: wp.array(dtype=float), drag: float, dt: float):
    i = wp.tid()
    x0[i] = x[i]
    if w[i] < 1.0e-6:                # frozen
        v[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    vn = wp.dot(v[i], n[i]) * n[i]
    vel = (v[i] - vn) * wp.exp(-0.25 * drag * dt) + vn * wp.exp(-drag * dt)
    vel = vel * par[0] + wp.vec3(0.0, 0.0, -9.81) * dt
    v[i] = vel
    x[i] = x[i] + vel * dt


@wp.kernel
def contacts(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), pad: wp.array(dtype=float), grip: wp.array(dtype=float), par: wp.array(dtype=float),
             on: wp.array(dtype=float), offset: float, side: float, cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: wp.array(dtype=float)):
    i = wp.tid()
    ch[i] = -1.0e6
    if on[i] == 0.0:
        return
    q = wp.mesh_query_point_sign_winding_number(mesh, x[i], 0.06)
    if not q.result:
        return
    m = wp.mesh_get(mesh)
    a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
    w = 1.0 - q.u - q.v
    p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x[i] - p
    l = wp.length(d)
    nn = wp.mesh_eval_face_normal(mesh, q.face)
    if l > 5.0e-4:
        nn = d / l * q.sign
    cp[i] = p
    cn[i] = nn * side                # side -1: the cloth is kept INSIDE this volume
    ch[i] = -0.025 * (1.0 - par[2]) + par[2] * (offset + pad[a] * q.u + pad[b] * q.v + pad[c] * w)
    mu[i] = par[3] * (grip[a] * q.u + grip[b] * q.v + grip[c] * w)


@wp.kernel
def contact_solve(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: wp.array(dtype=float)):
    i = wp.tid()
    c = wp.dot(x[i] - cp[i], cn[i]) - ch[i]
    if c >= 0.0:
        return
    c = wp.max(c, -0.004)            # what starts inside the body comes out over a few substeps
    p = x[i] - c * cn[i]
    t = p - x0[i]
    t = t - wp.dot(t, cn[i]) * cn[i]
    l = wp.length(t)
    if l > 1.0e-9:
        p = p - t * wp.min(1.0, mu[i] * (-c) / l)
    x[i] = p


@wp.kernel
def stretch(off: int, e: wp.array2d(dtype=int), rest: wp.array(dtype=float), alpha: wp.array(dtype=float), lam: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    k = off + wp.tid()
    i, j = e[k, 0], e[k, 1]
    s = w[i] + w[j]
    d = x[i] - x[j]
    l = wp.length(d)
    if l < 1.0e-9:
        return
    c = l - rest[k]
    a = alpha[k]
    if c < 0.0:
        a = a * 40.0                 # knit buckles easily under compression
    at = a / (dt * dt)
    dl = (-c - at * lam[k]) / (s + at)
    lam[k] += dl
    g = d / l * dl
    x[i] = x[i] + g * w[i]
    x[j] = x[j] - g * w[j]


@wp.kernel
def bend(off: int, s: wp.array2d(dtype=int), rest: wp.array(dtype=float), alpha: wp.array(dtype=float), lam: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    k = off + wp.tid()
    a, b, c, d = s[k, 0], s[k, 1], s[k, 2], s[k, 3]
    xa, xb, xc, xd = x[a], x[b], x[c], x[d]
    e = xb - xa
    l = wp.length(e)
    n0 = wp.cross(e, xc - xa)
    n1 = wp.cross(xd - xa, e)
    q0, q1 = wp.dot(n0, n0), wp.dot(n1, n1)
    if l < 1.0e-7 or q0 < 1.0e-18 or q1 < 1.0e-18:
        return
    C = wp.atan2(wp.dot(wp.cross(n0, n1), e) / l, wp.dot(n0, n1))
    gc = -l / q0 * n0                # gradients of the dihedral angle (Bridson et al. 2003)
    gd = -l / q1 * n1
    ga = -(wp.dot(xc - xb, e) / (l * q0) * n0 + wp.dot(xd - xb, e) / (l * q1) * n1)
    gb = -(gc + gd + ga)
    s2 = w[a] * wp.dot(ga, ga) + w[b] * wp.dot(gb, gb) + w[c] * wp.dot(gc, gc) + w[d] * wp.dot(gd, gd)
    at = alpha[k] / (dt * dt)
    dl = (rest[k] - C - at * lam[k]) / (s2 + at)
    lam[k] += dl
    x[a] = xa + ga * dl * w[a]
    x[b] = xb + gb * dl * w[b]
    x[c] = xc + gc * dl * w[c]
    x[d] = xd + gd * dl * w[d]


@wp.kernel
def self_contact(grid: wp.uint64, x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), r: float, dx: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out = wp.vec3(0.0, 0.0, 0.0)
    cnt = int(0)
    dx[i] = out
    if w[i] < 1.0e-6:
        return
    for j in wp.hash_grid_query(grid, x[i], r):
        if j == i or wp.length(rest[i] - rest[j]) < 3.0 * r:
            continue
        d = x[i] - x[j]
        l = wp.length(d)
        if l < r and l > 1.0e-8:
            out = out + d / l * (r - l) * (w[i] / (w[i] + w[j]))
            cnt += 1
    if cnt > 0:
        out = out / float(cnt)
    dx[i] = out


@wp.kernel
def add(x: wp.array(dtype=wp.vec3), dx: wp.array(dtype=wp.vec3)):
    x[wp.tid()] += dx[wp.tid()]


@wp.kernel
def hold(x: wp.array(dtype=wp.vec3), z: wp.array(dtype=float), k: wp.array(dtype=float)):
    i = wp.tid()
    if k[i] > 0.0:
        x[i] = x[i] + wp.vec3(0.0, 0.0, k[i] * (z[i] - x[i][2]))


@wp.kernel
def velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    u = (x[i] - x0[i]) / dt
    s = wp.length(u)
    if s > 3.0:
        u = u * (3.0 / s)
    v[i] = u


@wp.kernel
def face_n(f: wp.array2d(dtype=int), x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    a, b, c = f[k, 0], f[k, 1], f[k, 2]
    m = wp.cross(x[b] - x[a], x[c] - x[a])
    wp.atomic_add(n, a, m)
    wp.atomic_add(n, b, m)
    wp.atomic_add(n, c, m)


@wp.kernel
def unit_n(n: wp.array(dtype=wp.vec3)):
    n[wp.tid()] = wp.normalize(n[wp.tid()])


class Collider:
    """Frozen triangle mesh: body skin or the closed volume of a settled garment. pad: extra clearance (m), grip: friction factor, both per vertex.
    on: per vertex of the moving cloth, which of them this collider acts on."""

    def __init__(self, v, tri, dev, offset, pad=None, grip=None, on=None, inside=False):
        self.v, self.tri, self.offset, self.on, self.side = v, tri, offset, on, -1.0 if inside else 1.0
        self.mesh = wp.Mesh(points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(tri.ravel().astype(np.int32), dtype=int, device=dev), support_winding_number=True)
        one = np.ones(len(v))
        self.pad, self.grip = (wp.array(np.asarray(q, np.float32), dtype=float, device=dev) for q in (0 * one if pad is None else pad, one if grip is None else grip))


class Cloth:
    def __init__(self, P, dev, fabric, factors, substeps=64, iterations=24):
        self.P, self.dev, self.fab = P, dev, fabric
        self.sub, self.it, self.dt = substeps, iterations, 1.0 / (FPS * substeps)
        self.e, self.l, self.diag, self.T = gr.constraints(P)
        n = self.n = P["n"]
        L = dict(zip(map(tuple, self.e.tolist()), self.l.tolist()))
        get = lambda a, b: np.array([L[(min(i, j), max(i, j))] for i, j in zip(a.tolist(), b.tolist())])
        T = self.T
        l3 = np.stack([get(T[:, 0], T[:, 1]), get(T[:, 1], T[:, 2]), get(T[:, 2], T[:, 0])], 1)
        s = l3.sum(1) / 2
        A = np.sqrt(np.maximum(s * np.prod(s[:, None] - l3, 1), 1e-14))       # flat area
        va = np.zeros(n)
        for k in range(3):
            np.add.at(va, T[:, k], A / 3)
        w = 1 / np.maximum(va * fabric["density"], 1e-6)
        al = np.where(self.diag, 6.0, 1.0) / fabric["stretch"]                 # cloth shears more easily than it stretches
        o, self.ec = colour(self.e, n)
        S = dihedrals(T)
        fa = {}
        for t, a in zip(T.tolist(), A.tolist()):
            for k in range(3):
                fa[(t[k], t[(k + 1) % 3])] = a
        area2 = np.array([fa[(a, b)] + fa[(b, a)] for a, b in S[:, :2].tolist()])
        wgt = np.minimum(3 * get(S[:, 0], S[:, 1]) ** 2 / area2, 40)
        self.factors = np.asarray(factors, float)
        ab = 1 / (fabric["bend"] * wgt * np.minimum(self.factors[S[:, 0]], self.factors[S[:, 1]]))
        fold = {(min(int(a), int(b)), max(int(a), int(b))): x for a, b, x in P.get("folds", ())}
        ra = np.array([fold.get((a, b), 0.0) for a, b in S[:, :2].tolist()])
        o2, self.bc = colour(S, n)
        V = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
        F = self.F = lambda q: wp.array(np.asarray(q, np.float32), dtype=float, device=dev)
        I = lambda q: wp.array(np.asarray(q, np.int32), dtype=int, ndim=2, device=dev)
        z = np.zeros((n, 3))
        self.x, self.v, self.x0, self.nrm, self.dx, self.rest = (V(z) for _ in range(6))
        self.V, self.w, self.hz, self.hk = V, F(w), F(np.zeros(n)), F(np.zeros(n))
        self.E, self.R, self.AE, self.LE = I(self.e[o]), F(self.l[o]), F(al[o]), F(0 * self.l)
        self.S, self.RB, self.AB, self.LB, self.f = I(S[o2]), F(ra[o2]), F(ab[o2]), F(0 * ab), I(T)
        self.par = F([1.0, 0.0, 1.0, fabric["friction"]])                      # damping, (unused), growth of the contact offset, friction
        self.grid = wp.HashGrid(128, 128, 128, device=dev)

    def substep(self, cols):
        L, d, n = wp.launch, self.dev, self.n
        self.nrm.zero_()
        L(face_n, len(self.f), [self.f, self.x], [self.nrm], device=d)
        L(unit_n, n, [self.nrm], device=d)
        L(predict, n, [self.x, self.v, self.x0, self.nrm, self.w, self.par, self.fab["drag"], self.dt], device=d)
        self.grid.build(self.x, SELF_R)
        L(self_contact, n, [self.grid.id, self.x, self.rest, self.w, SELF_R], [self.dx], device=d)
        L(add, n, [self.x, self.dx], device=d)
        L(hold, n, [self.x, self.hz, self.hk], device=d)
        self.LE.zero_(), self.LB.zero_()
        half = max(1, self.it // 2)

        def find():
            for c, b in cols:
                L(contacts, n, [c.mesh.id, self.x, c.pad, c.grip, self.par, b[4], c.offset, c.side], b[:4], device=d)

        def solve():
            for c, b in reversed(cols):                                       # the first collider, the skin, has the last word
                L(contact_solve, n, [self.x, self.x0, *b[:4]], device=d)
        for i in range(self.it):
            if i % half == 0:
                find()
            for a, b in zip(self.bc[:-1], self.bc[1:]):
                L(bend, int(b - a), [int(a), self.S, self.RB, self.AB, self.LB, self.x, self.w, self.dt], device=d)
            for a, b in zip(self.ec[:-1], self.ec[1:]):
                L(stretch, int(b - a), [int(a), self.E, self.R, self.AE, self.LE, self.x, self.w, self.dt], device=d)
            solve()
        find(), solve()
        L(velocity, n, [self.x, self.x0, self.v, self.dt], device=d)

    def settle(self, X, colliders, frames, grow=0, damp=((0, 0.2, 0.3, 0.7, 1), (45, 45, 5, 5, 30)), level=0.0, held=None, frozen=None):
        """damp: velocity damping rate (1/s) over the run; strong while the start shape snaps to its rest lengths, then almost free.
        level: share of the run in which P["level"] vertices are pulled left-right even, as a wearer straightens a garment.
        grow: frames in which the contact offsets rise from -25 mm (the start shape may touch) to their value.
        held: (height, strength per substep) per vertex, for a fastened waistband. frozen: vertices that do not move."""
        cols = []
        for c in colliders:
            on = np.ones(self.n) if c.on is None else np.asarray(c.on, float)
            on = on if frozen is None else on * ~frozen
            cols.append((c, [self.V(np.zeros((self.n, 3))), self.V(np.zeros((self.n, 3))), self.F(np.zeros(self.n)), self.F(np.zeros(self.n)), self.F(on)]))
        hz, hk = held if held is not None else (np.zeros(self.n), np.zeros(self.n))
        self.hz.assign(hz.astype(np.float32)), self.hk.assign(hk.astype(np.float32))
        w = self.w.numpy()
        if frozen is not None:
            self.w.assign(np.where(frozen, 1e-9, w).astype(np.float32))
        for q in (self.x, self.x0, self.rest):
            q.assign(X.astype(np.float32))
        self.v.zero_()
        with wp.ScopedCapture(device=self.dev) as cap:
            self.substep(cols)
        for q in (self.x, self.x0):
            q.assign(X.astype(np.float32))
        self.v.zero_()
        speed, mir, lev = [], self.P["mirror"], self.P["level"]
        for k in range(frames):
            g = min(1.0, (k + 1) / grow) if grow else 1.0
            self.par.assign(np.array([np.exp(-np.interp(k / max(frames - 1, 1), *damp) * self.dt), 0, g, self.fab["friction"] * (0.1 if g < 1 else 1.0)], np.float32))
            for _ in range(self.sub):
                wp.capture_launch(cap.graph)
            if k < level * frames:
                Y = self.x.numpy()
                self.x.assign((Y + 0.5 * lev[:, None] * (Y[mir] * [-1, 1, 1] - Y)).astype(np.float32))
            if k % 10 == 9 or k == frames - 1:
                speed.append(round(float(np.percentile(np.linalg.norm(self.v.numpy(), axis=1), 99)), 4))
        self.w.assign(w)
        Y = self.x.numpy().astype(float)
        if not np.isfinite(Y).all():
            raise SystemExit("simulation diverged")
        return Y, speed

    def strain(self, X):
        """Tension (%) of the grain edges, and of the bias diagonals."""
        s = 100 * (np.linalg.norm(X[self.e[:, 0]] - X[self.e[:, 1]], axis=1) / self.l - 1)
        q = lambda x: [round(float(v), 2) for v in np.percentile(x, [50, 95, 99, 100])]
        return {"grain_p50_p95_p99_max": q(s[~self.diag]), "bias_p50_p95_p99_max": q(s[self.diag]), "all_p99": round(float(np.percentile(s, 99)), 2)}
