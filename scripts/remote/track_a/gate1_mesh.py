"""The lip closure of assemble_gate1_head.py, as a function (that script mixes it with Blender code)."""
import numpy as np


def closed_lip_vertices(V, G):
    """V: unposed_expression_verts of the frozen Gate 1 fit; G: GNM Head vertex groups (bool)."""
    V = V.copy()
    up, lo = V[G["upper_lip"]], V[G["lower_lip"]]
    half = 0.9 * np.abs(up[:, 0]).max()
    xs = np.linspace(-half, half, 41)
    near = lambda p, x: p[np.abs(p[:, 0] - x) < 0.003]
    yu = np.array([near(up, x)[:, 1].min() for x in xs])
    yl = np.array([near(lo, x)[:, 1].max() for x in xs])
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.5) ** 2)
    sm = lambda v: np.convolve(np.pad(v, 6, mode="edge"), k / k.sum(), "valid")
    gap = sm(np.clip(yu - yl + 0.0016, 0, 0.0025)) * np.clip((half - np.abs(xs)) / 0.005, 0, 1)
    soft = ~(G["teeth"] | G["gums"] | G["tongue"] | G["eyes"])
    dy = V[:, 1] - np.interp(V[:, 0], xs, sm((yu + yl) / 2))
    move = 0.5 * np.interp(V[:, 0], xs, gap, 0, 0) * np.exp(-(dy / 0.006) ** 2) * (V[:, 2] > lo[:, 2].min() - 0.012)
    V[:, 1] -= np.where(soft, np.sign(dy) * move, 0)
    return V
