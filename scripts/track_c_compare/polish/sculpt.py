"""Relief that a solver cell of 4 mm cannot hold: knife pleats, pressed creases, elbow and knee breaks. Displacements along the normal of the settled dense grid,
defined in pattern metres. The later layer is always draped over, and cleared against, the sculpted one. numpy only."""
import numpy as np
from grid import smooth

PLEAT_DEPTH, PLEAT_LOW = 0.0075, 0.165      # m: height of the pressed fold edge, where the pleat has run out below the waist seam
CREASE = 0.0045


def crescent(u, v, c, half, angle, width, bow):
    """One break fold: a rounded ridge along a slightly bowed line through c, falling off at both ends. Returns 0..1."""
    a = np.radians(angle)
    s, t = (u - c[0]) * np.cos(a) + (v - c[1]) * np.sin(a), -(u - c[0]) * np.sin(a) + (v - c[1]) * np.cos(a)
    t = t - bow * (s / half) ** 2
    w = width * (1.15 - 0.35 * np.clip(np.abs(s) / half, 0, 1))
    ridge = np.exp(-(t / w) ** 2) - 0.55 * np.exp(-((t + 1.9 * w) / (1.15 * w)) ** 2)      # a fold is a ridge with a valley at its lower side
    return ridge * np.clip(1 - (s / half) ** 2, 0, 1) ** 1.5


def trousers(P):
    """Height field on every vertex: two knife pleats per front, the pressed centre crease front and back, soft breaks at the knee and above the hem."""
    h, w = np.zeros(P["n"]), np.zeros(P["n"])
    d = P["depth"]
    s = P["size"]
    run = smooth((PLEAT_LOW - d) / 0.11) * smooth((d + 0.004) / 0.010)
    for side in ("front", "back"):
        X = P["x"][side]
        c = P["crease"][side == "back"]
        xc = X[:, c]
        q = X - xc[:, None]
        crease = np.exp(-np.abs(q) / 0.0065) * (CREASE * (smooth((d - 0.07) / 0.12) if side == "front" else smooth((d - 0.24) / 0.10)))[:, None]
        crease *= (1 - 0.25 * smooth((d - 0.80) / 0.12))[:, None]
        f = crease
        if side == "front":
            for k, (a0, a1) in enumerate(P["feet"]):                                          # cloth lies towards the side seam: gentle rise from the centre, sharp drop at the fold edge
                e = X[:, P["apex"][k]][:, None]
                t = X - e
                rise = np.clip(1 + t / 0.024, 0, 1) ** 1.6 * (t <= 0.0005)
                drop = np.clip(1 - t / 0.0070, 0, 1) * (t > 0.0005)
                under = -0.28 * np.exp(-((t - 0.0110) / 0.0060) ** 2)
                f = f + (PLEAT_DEPTH * run)[:, None] * (rise + drop + under)
        for sd, m in (("left", 1), ("right", -1)):
            rng, g = np.random.default_rng(11 + 2 * (side == "back") + (sd == "left")), np.zeros_like(X)
            D = np.repeat(d[:, None], X.shape[1], 1)
            kn = 0.56 * s["length"]                                                           # knee
            if side == "front":
                spots = [(-0.050, kn - 0.050, 0.110, 24, 0.0095, 0.0026), (0.055, kn - 0.005, 0.100, -22, 0.0095, 0.0024), (-0.045, 0.835, 0.100, 14, 0.0095, 0.0030), (0.045, 0.862, 0.110, -12, 0.0100, 0.0036), (-0.01, 0.898, 0.110, 6, 0.0095, 0.0034)]
            else:
                spots = [(-0.055, kn - 0.040, 0.110, 24, 0.0095, 0.0036), (0.050, kn - 0.012, 0.105, -20, 0.0095, 0.0036), (-0.035, kn + 0.022, 0.110, 12, 0.0095, 0.0032), (0.050, kn + 0.050, 0.095, -26, 0.0100, 0.0026), (0.040, 0.835, 0.105, 14, 0.0100, 0.0030), (-0.040, 0.868, 0.105, -12, 0.0100, 0.0034), (0.0, 0.30, 0.080, -30, 0.0105, 0.0028), (0.055, 0.332, 0.080, -34, 0.0105, 0.0024)]
            for x0, y0, half, ang, wd, amp in spots:
                j = rng.normal(0, 1, 5)
                g += amp * (1 + 0.15 * j[0]) * crescent(q, D, (x0 + 0.008 * j[1], y0 + 0.010 * j[2]), half, ang + 5 * j[3], wd * (1 + 0.12 * j[4]), 0.022)
            g = g * (1 - 0.65 * np.exp(-(q / 0.011) ** 2))                                    # the pressed line stays straight
            a = P["ids"][f"{side}_{sd}"]
            edge = smooth(np.minimum(X - X[:, :1], X[:, -1:] - X) / 0.03)                     # nothing at the seams: both pieces meet there
            np.add.at(h, a, (f + g * smooth((s["length"] - 0.03 - D) / 0.03)) * edge), np.add.at(w, a, 1)
    return h / np.maximum(w, 1)


def blazer(P):
    """Elbow breaks at the inner bend, soft folds of the upper sleeve below the pad, drag folds on the back from the shoulder blades to the waist."""
    h, w = np.zeros(P["n"]), np.zeros(P["n"])
    for sd in ("left", "right"):
        rng = np.random.default_rng(3 + (sd == "left"))
        n = f"sleeve_{sd}"
        x, a = P["flat"][n], P["ids"][n]
        half, L = np.abs(x[:, -1:, 0]).max(1, keepdims=True), -x[-1, 0, 1]
        u, v = x[..., 0], -x[..., 1]
        g = np.zeros(u.shape)
        el = 0.50 * L
        m = 1 if sd == "left" else -1
        for x0, y0, hf, ang, wd, amp in ((-0.055, el - 0.055, 0.075, 24, 0.0115, 0.0042), (-0.060, el - 0.018, 0.080, 10, 0.0105, 0.0052), (-0.055, el + 0.020, 0.080, -8, 0.0105, 0.0050), (-0.050, el + 0.060, 0.075, -24, 0.012, 0.0040),
                                         (0.060, el - 0.030, 0.070, -28, 0.013, 0.0030), (0.065, el + 0.030, 0.065, 26, 0.013, 0.0028), (-0.030, 0.150, 0.080, 34, 0.015, 0.0034), (0.055, 0.175, 0.075, -36, 0.015, 0.0030), (0.0, L - 0.105, 0.085, 14, 0.014, 0.0028)):
            j = rng.normal(0, 1, 5)
            g += amp * (1 + 0.12 * j[0]) * crescent(m * u, v, (x0 + 0.006 * j[1], y0 + 0.007 * j[2]), hf, ang + 5 * j[3], wd * (1 + 0.1 * j[4]), 0.016)
        edge = smooth((half - np.abs(u)) / 0.02) * smooth((v - 0.05) / 0.05) * smooth((L - 0.055 - v) / 0.03)
        np.add.at(h, a, g * edge), np.add.at(w, a, 1)
        n = f"back_{sd}"
        x, a = P["flat"][n], P["ids"][n]
        u, v = np.abs(x[..., 0]), -x[..., 1]
        g = np.zeros(u.shape)
        for x0, y0, hf, ang, wd, amp in ((0.105, 0.215, 0.120, 78, 0.017, 0.0042), (0.155, 0.235, 0.110, 70, 0.015, 0.0038), (0.075, 0.375, 0.090, 22, 0.015, 0.0034), (0.110, 0.415, 0.090, 14, 0.015, 0.0032), (0.120, 0.565, 0.120, 84, 0.018, 0.0034)):
            j = rng.normal(0, 1, 5)
            g += amp * (1 + 0.15 * j[0]) * crescent(u, v, (x0 + 0.007 * j[1], y0 + 0.008 * j[2]), hf, ang + 4 * j[3], wd * (1 + 0.1 * j[4]), 0.012)
        side = np.abs(x[:, -1:, 0])
        edge = smooth((u - 0.012) / 0.03) * smooth((side - u) / 0.03) * smooth((v - 0.10) / 0.05) * smooth((-x[:1, :, 1] - 0.05 - v) / 0.03)
        np.add.at(h, a, g * edge), np.add.at(w, a, 1)
    return h / np.maximum(w, 1)


def apply(X, N, h, T, normals):
    """Move along the normal; a second, half-sized pass on the new normals keeps steep folds from shearing."""
    Y = X + N * (0.5 * h)[:, None]
    M = normals(Y, T)
    return Y + M * (0.5 * h)[:, None]


def even_border(P, X, rounds=14, keep=0.35):
    """The curved front hem ran in straight steps from cell to cell: fair the free edge along itself, fading out over three rows."""
    e = np.concatenate([np.sort(P["quads"][:, [a, b]], 1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    u, c = np.unique(e, axis=0, return_counts=True)
    all_, u = u, u[c == 1]
    n = np.zeros(len(X))
    np.add.at(n, u.ravel(), 1)
    low = X[:, 2] < X[:, 2].min() + 0.16                                                      # torso hem only; cuffs, collar and vent stay
    on = (n == 2) & low & (np.abs(X[:, 0]) > 0.02)
    Y = X.copy()
    for lam in (0.5, -0.52) * rounds:
        s = np.zeros_like(X)
        np.add.at(s, u[:, 0], Y[u[:, 1]]), np.add.at(s, u[:, 1], Y[u[:, 0]])
        Y[on] += lam * (s[on] / 2 - Y[on])
    d, w = Y - X, on.astype(float)
    for _ in range(3):                                                                        # carry the shift inwards
        s, k = np.zeros_like(X), np.zeros(len(X))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(s, all_[:, a], d[all_[:, b]]), np.add.at(k, all_[:, a], 1)
        d = np.where(on[:, None], d, 0.75 * s / np.maximum(k, 1)[:, None])
    return X + d
