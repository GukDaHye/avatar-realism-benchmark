"""The Gate 2 winner (Track C, Mode 2) as solver state: pattern, rest lengths, bending factors, settled shape. Read only."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "track_c")]
import cloth  # noqa: E402
import finish as fi  # noqa: E402
import pattern as pt  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
OUT = f"{GB}/outputs/phase25"
WORK = f"{OUT}/work"
CHEST_PAD = 0.0125  # collider pad of the winner, front of the bust only (Track C convert_tee.py)
if not os.environ.get("HOME", "").startswith(GB):
    raise SystemExit("source /home/higgs/garment-tee-bench/.env first")


class State:
    def __init__(self, staged):
        z = np.load(f"{staged}/winner_settled.npz")
        with open(f"{staged}/meta.json") as f:
            m = json.load(f)
        hem, back = m["front"]["hem_width"] / m["front"]["chest_width"], m["back"]["chest_width"] / m["front"]["chest_width"]
        self.P0, self.P1 = pt.build(1, hem, back), pt.build(2, hem, back)
        for n in fi.PIECES:  # the rebuilt pattern must be the winner's pattern, vertex by vertex
            assert np.array_equal(self.P1["ids"][n], z[f"grid_{n}"]) and np.allclose(self.P1["flat"][n], z[f"flat_{n}"], atol=1e-9), n
        self.X, self.T, self.stiffer = z["vertices"].astype(float), z["triangles"].astype(int), z["bend_factor"] / pt.vertex_tags(self.P1)
        self.edges, self.rest, self.bias, self.anchor = z["edges"], z["edge_rest_m"], z["edge_is_bias"], z["anchor_mask"]
        self.sub = np.empty(self.P0["n"], int)      # vertex of the simulation mesh behind every web vertex
        for n in fi.PIECES:
            self.sub[self.P0["ids"][n]] = self.P1["ids"][n][::2, ::2]
        self.T0 = pt.constraints(self.P0)[3]
        with open(f"{GB}/outputs/mannequin/mannequin_landmarks.json") as f:
            self.lm = json.load(f)["presets"]["base"]

    def zones(self, v):
        """Pad (m) and friction factor per body vertex, as in the static drape."""
        a, x, z = np.array(self.lm["shoulder_left"]["acromion_surface"]), np.abs(v[:, 0]), v[:, 2]
        carry = (z > a[2] - 0.030) & (x < a[0] + 0.045) & (z < 1.43)
        up = lambda t: (lambda u: u * u * (3 - 2 * u))(np.clip(t, 0, 1))
        zb = self.lm["rings"]["bust"]["center"][2]
        pad = CHEST_PAD * up((zb + 0.13 - z) / 0.07) * up((z - zb + 0.13) / 0.07) * up((0.175 - x) / 0.05) * (v[:, 1] < -0.02)
        return pad, np.where(carry, 3.0, 0.8)

    def strain(self, X):
        return 100 * (np.linalg.norm(X[self.edges[:, 0]] - X[self.edges[:, 1]], axis=1) / self.rest - 1)

    def strain_report(self, X):
        """Tension over all 24 frames against the flat pattern lengths; `print` = edges under the lettering."""
        e = np.stack([self.strain(x) for x in X])
        pr = (self.stiffer[self.edges] > 3).all(1)
        q = lambda a: [round(float(v), 2) for v in np.percentile(a, [50, 95, 99, 100])]
        w = np.percentile(e, 99, axis=1)
        return dict(strain_all_edges_pct_p50_p95_p99_max=q(e), strain_grain_pct_p50_p95_p99_max=q(e[:, ~self.bias]), strain_print_pct_p50_p95_p99_max=q(e[:, pr]),
                    strain_p99_per_frame=w.round(2).tolist(), strain_p99_worst_frame=int(w.argmax()), strain_f00_note="F00 is the static Gate 2 drape (Track C)")


if __name__ == "__main__":  # tee_state.py <staged>: topology for measure_dynamic.py
    st = State(sys.argv[1])
    os.makedirs(WORK, exist_ok=True)
    np.savez_compressed(f"{WORK}/grid.npz", dense_tri=st.T, web_tri=st.T0, **st.P1["ids"])
