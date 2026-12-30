"""Let a sewn cloth mesh hang on the resting body: GPU XPBD in NVIDIA Warp (Apache-2.0). Constraint kernels follow Part 2 phase25/warp_xpbd_cloth.py.

Nothing is pinned. The cloth rests on neck and shoulders by contact and friction; the contact offset is given per body vertex
(about 4 mm at the shoulders, more elsewhere = the wanted air layer), so loose cloth is never pulled towards the skin."""
import numpy as np
import warp as wp


def edges(f):
    return np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)


def hinges(f):
    """(a, b, c, d) of every inner edge a-b with the opposite corners c (face where a->b runs forward) and d."""
    h = np.concatenate([f[:, [0, 1, 2]], f[:, [1, 2, 0]], f[:, [2, 0, 1]]])
    k = np.sort(h[:, :2], 1)
    o = np.lexsort((k[:, 1], k[:, 0]))
    h, k = h[o], k[o]
    i = np.flatnonzero((k[1:] == k[:-1]).all(1))
    a, b = h[i], h[i + 1]
    return np.c_[a[:, 0], a[:, 1], a[:, 2], b[:, 2]]


def angles(v, s):
    """Fold angle at every hinge, same sign as in the bend kernel."""
    a, b, c, d = (v[s[:, k]] for k in range(4))
    e = b - a
    l = np.maximum(np.linalg.norm(e, axis=1), 1e-12)
    n0, n1 = np.cross(e, c - a), np.cross(d - a, e)
    return np.arctan2((np.cross(n0, n1) * e).sum(1) / l, (n0 * n1).sum(1))


def colour(cons, n):
    used, col = [0] * n, np.empty(len(cons), int)
    for i, c in enumerate(cons.tolist()):
        b = 0
        for k in c:
            b |= used[k]
        x = (~b & (b + 1)).bit_length() - 1
        col[i] = x
        for k in c:
            used[k] |= 1 << x
    order = np.argsort(col, kind="stable")
    return order, np.r_[0, np.cumsum(np.bincount(col))]


@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), damp: wp.array(dtype=float), g: wp.array(dtype=float), dt: float):
    i = wp.tid()
    x0[i] = x[i]
    vel = v[i] * damp[0] + wp.vec3(0.0, 0.0, -9.81 * g[0]) * dt
    x[i] = x[i] + vel * dt


@wp.kernel
def contacts(mesh: wp.uint64, off: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float)):
    i = wp.tid()
    ch[i] = -1.0
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 0.08)
    if not q.result:
        return
    m = wp.mesh_get(mesh)
    a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
    p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x[i] - p
    l = wp.length(d)
    nn = wp.mesh_eval_face_normal(mesh, q.face)
    if l > 5.0e-4:
        nn = d / l * q.sign
    cp[i] = p
    cn[i] = nn
    ch[i] = off[a] * q.u + off[b] * q.v + off[c] * (1.0 - q.u - q.v)


@wp.kernel
def contact_solve(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: float):
    i = wp.tid()
    if ch[i] < 0.0:
        return
    c = wp.dot(x[i] - cp[i], cn[i]) - ch[i]
    if c >= 0.0:
        return
    c = wp.max(c, -0.004)  # deep starts are resolved gently
    p = x[i] - c * cn[i]
    t = p - x0[i]
    t = t - wp.dot(t, cn[i]) * cn[i]
    l = wp.length(t)
    if l > 1.0e-9:
        p = p - t * wp.min(1.0, mu * (-c) / l)
    x[i] = p


@wp.kernel
def stretch(off: int, e: wp.array2d(dtype=int), rest: wp.array(dtype=float), alpha: float, lam: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    k = off + wp.tid()
    i, j = e[k, 0], e[k, 1]
    s = w[i] + w[j]
    d = x[i] - x[j]
    l = wp.length(d)
    if l < 1.0e-9:
        return
    c = l - rest[k]
    a = alpha
    if c < 0.0:
        a = a * 20.0  # knit buckles easily under compression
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
    C = wp.atan2(wp.dot(wp.cross(n0, n1), e) / l, wp.dot(n0, n1)) - rest[k]
    if C > 3.14159265:
        C = C - 6.2831853
    if C < -3.14159265:
        C = C + 6.2831853
    gc = -l / q0 * n0
    gd = -l / q1 * n1
    ga = -(wp.dot(xc - xb, e) / (l * q0) * n0 + wp.dot(xd - xb, e) / (l * q1) * n1)
    gb = -(gc + gd + ga)
    s2 = w[a] * wp.dot(ga, ga) + w[b] * wp.dot(gb, gb) + w[c] * wp.dot(gc, gc) + w[d] * wp.dot(gd, gd)
    at = alpha[k] / (dt * dt)
    dl = (-C - at * lam[k]) / (s2 + at)
    lam[k] += dl
    x[a] = xa + ga * dl * w[a]
    x[b] = xb + gb * dl * w[b]
    x[c] = xc + gc * dl * w[c]
    x[d] = xd + gd * dl * w[d]


@wp.kernel
def self_contact(grid: wp.uint64, x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), r: float, dx: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out = wp.vec3(0.0, 0.0, 0.0)
    cnt = int(0)
    for j in wp.hash_grid_query(grid, x[i], r):
        if j == i or wp.length(rest[i] - rest[j]) < 2.5 * r:
            continue
        d = x[i] - x[j]
        l = wp.length(d)
        if l < r and l > 1.0e-8:
            out = out + d / l * (r - l) * 0.5
            cnt += 1
    if cnt > 0:
        out = out / float(cnt)
    dx[i] = out


@wp.kernel
def add(x: wp.array(dtype=wp.vec3), dx: wp.array(dtype=wp.vec3)):
    x[wp.tid()] += dx[wp.tid()]


@wp.kernel
def velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    u = (x[i] - x0[i]) / dt
    s = wp.length(u)
    if s > 3.0:
        u = u * (3.0 / s)
    v[i] = u


def settle(x0, f, rest_v, body_v, body_t, offset, sec=1.5, substeps=1000, iterations=12, density=0.17, k_stretch=1500.0, k_bend=6e-6, rest_angle=False, fold_keep=None, mu=0.45, self_r=0.004, ramp=0.4, log=None):
    """x0: start positions. rest_v: positions that define edge lengths (the TRELLIS.2 surface). substeps: per second."""
    wp.config.quiet = True
    wp.init()
    dev = wp.get_device("cuda:0")
    n, dt = len(x0), 1.0 / substeps
    e, s = edges(f), hinges(f)
    area = np.zeros(n)
    fa = np.linalg.norm(np.cross(rest_v[f[:, 1]] - rest_v[f[:, 0]], rest_v[f[:, 2]] - rest_v[f[:, 0]]), axis=1) / 2
    for k in range(3):
        np.add.at(area, f[:, k], fa / 3)
    w = 1 / np.maximum(area * density, 1e-7)
    L = np.linalg.norm(rest_v[e[:, 0]] - rest_v[e[:, 1]], axis=1)
    L0 = np.linalg.norm(x0[e[:, 0]] - x0[e[:, 1]], axis=1)
    hl = np.linalg.norm(rest_v[s[:, 0]] - rest_v[s[:, 1]], axis=1)
    cr = lambda a, b, c: np.linalg.norm(np.cross(rest_v[s[:, b]] - rest_v[s[:, a]], rest_v[s[:, c]] - rest_v[s[:, a]]), axis=1) / 2
    ab = 1 / (k_bend * np.minimum(3 * hl ** 2 / np.maximum(cr(0, 1, 2) + cr(0, 1, 3), 1e-12), 60))
    o, ec = colour(e, n)
    e, L, L0 = e[o], L[o], L0[o]
    o, bc = colour(s, n)
    s, ab = s[o], ab[o]
    th = angles(rest_v, s) if rest_angle else np.zeros(len(s))
    if fold_keep is not None:
        th = th * fold_keep[s].min(1)
    V = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    F = lambda q: wp.array(np.asarray(q, np.float32), dtype=float, device=dev)
    I = lambda q, d=2: wp.array(np.asarray(q, np.int32), dtype=int, ndim=d, device=dev)
    x, v, xp, dx, W = V(x0), V(0 * x0), V(x0), V(0 * x0), F(w)
    rest, E, R, LE = V(rest_v), I(e), F(L), F(0 * L)
    S, TH, AB, LB = I(s), F(th), F(ab), F(0 * th)
    cp, cn, ch, off = V(0 * x0), V(0 * x0), F(np.zeros(n)), F(offset)
    mesh = wp.Mesh(points=V(body_v), indices=wp.array(body_t.ravel().astype(np.int32), dtype=int, device=dev))
    grid = wp.HashGrid(128, 128, 128, device=dev)
    damp, grav = F([0.98]), F([0.0])
    grid.build(x, self_r)

    def sub():
        wp.launch(predict, n, [x, v, xp, damp, grav, dt], device=dev)
        if self_r:
            grid.build(x, self_r)
            wp.launch(self_contact, n, [grid.id, x, rest, self_r], [dx], device=dev)
            wp.launch(add, n, [x, dx], device=dev)
        LE.zero_(), LB.zero_()
        wp.launch(contacts, n, [mesh.id, off, x], [cp, cn, ch], device=dev)
        for _ in range(iterations):
            for a, b in zip(bc[:-1], bc[1:]):
                wp.launch(bend, int(b - a), [int(a), S, TH, AB, LB, x, W, dt], device=dev)
            for a, b in zip(ec[:-1], ec[1:]):
                wp.launch(stretch, int(b - a), [int(a), E, R, 1.0 / k_stretch, LE, x, W, dt], device=dev)
            wp.launch(contact_solve, n, [x, xp, cp, cn, ch, mu], device=dev)
        wp.launch(velocity, n, [x, xp, v, dt], device=dev)
    with wp.ScopedCapture(device=dev) as c:
        sub()
    x.assign(x0.astype(np.float32)), v.zero_()
    steps, speed = int(sec * substeps), []
    for k in range(steps):
        if k % 20 == 0:
            t = k / steps
            a = min(1.0, t / max(ramp, 1e-6))
            R.assign((L0 + (L - L0) * a).astype(np.float32))  # the stretched start shrinks to its real lengths
            grav.fill_(min(1.0, 0.2 + a)), damp.fill_(float(np.interp(t, [0, 0.6, 1], [0.985, 0.997, 0.990])))
        wp.capture_launch(c.graph)
        if k % max(1, steps // 8) == 0 or k == steps - 1:
            speed.append(round(float(np.percentile(np.linalg.norm(v.numpy(), axis=1), 99)), 4))
    X = x.numpy().astype(float)
    assert np.isfinite(X).all(), "simulation diverged"
    st = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) / L - 1
    r = {"vertices": n, "steps": steps, "iterations": iterations, "speed_p99_m_s": speed, "edge_strain_pct_p5_p50_p95_p99": (100 * np.percentile(st, [5, 50, 95, 99])).round(2).tolist()}
    if log is not None:
        log.append(r)
    return X
