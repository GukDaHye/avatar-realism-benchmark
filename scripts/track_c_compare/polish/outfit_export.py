#!/usr/bin/env python3
"""Finished outfit states -> textures, 2K occlusion per garment, shells, details, plain GLB.   outfit_export.py   -> outputs/build/outfit_plain.glb, outfit_export.json"""
import json
import time

import common as co
import numpy as np
import tee_pattern as tp

GRID = dict(tp.GRID)
import tee_export as te  # noqa: E402  (its tee uses a finer grid than the outfit)
tp.GRID.update(GRID)
import details as de  # noqa: E402
import drape as dr  # noqa: E402
import drape3 as d3  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import jacket_finish as jf  # noqa: E402
import jacket_pattern as jp  # noqa: E402
import outfit_drape as od  # noqa: E402
import shell as sh  # noqa: E402
import trouser_pattern as tr  # noqa: E402
import weave as wv  # noqa: E402
from PIL import Image  # noqa: E402

PX = 2048
SHEEN = {"trousers": (0.28, 0.284, 0.292), "blazer": (0.38, 0.31, 0.28)}
HEATHER = 0.11                                            # trousers only: without it dark cloth reads as satin from a distance; the blazer stays plain like its lapels and flaps
UNDER_SHEEN = {"trousers": 0.62, "blazer": 0.88}          # linear factor on the measured cloth colour: the requested sheen adds light on top of it
HORN = {"trousers": (0.055, 0.052, 0.050), "blazer": (0.115, 0.062, 0.034)}                   # linear; button colour of the photos, slightly lifted because their centre lies in shade


def shell_parts(P, X, N, thick, uv0, uv1, names, material, step=1, inner=None):
    """Outer face on the full grid (step 1) or the inner face (inner = material) on every step-th row and column."""
    out = []
    for n in names:
        a = P["ids"][n]
        r, c = (np.unique(np.r_[np.arange(0, k, step), k - 1]) for k in a.shape)
        a, sg = a[np.ix_(r, c)], P["sign"][n]
        i = np.arange(a.size).reshape(a.shape)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        q = q if (sg > 0) != bool(inner) else q[:, ::-1]
        x, m = X[a].reshape(-1, 3), N[a].reshape(-1, 3)
        d = np.linalg.norm(x[q[:, 0]] - x[q[:, 2]], axis=1) <= np.linalg.norm(x[q[:, 1]] - x[q[:, 3]], axis=1)
        t = np.where(d[:, None, None], q[:, [[0, 1, 2], [0, 2, 3]]], q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        pick = lambda f: f(n)[np.ix_(r, c)].reshape(-1, 2)
        out.append(dict(pos=x + (0 if inner else thick) * m, nrm=-m if inner else m, uv0=pick(uv0), uv1=pick(uv1), tri=t, material=inner or material, name=n))
    return out


def rims(P, X, N, thick, uv0, uv1, material, step=1):
    """Cut edge of the cloth wherever a piece ends without a neighbour."""
    e = np.concatenate([np.sort(P["quads"][:, [a, b]], 1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    u, c = np.unique(e, axis=0, return_counts=True)
    border, out = {tuple(x) for x in u[c == 1].tolist()}, []
    for n, a in P["ids"].items():
        U0, U1 = uv0(n), uv1(n)
        for s, i in (((0, slice(None)), (1, slice(None))), ((-1, slice(None)), (-2, slice(None))), ((slice(None), 0), (slice(None), 1)), ((slice(None), -1), (slice(None), -2))):
            line, nxt = a[s], a[i]
            k = np.flatnonzero([tuple(sorted(z)) in border for z in zip(line[:-1].tolist(), line[1:].tolist())])
            if not len(k):
                continue
            t = np.gradient(X[line], axis=0)
            d = np.cross(t, N[line])                                                          # from the edge itself: at a corner the next row may lie along the edge
            d *= np.sign((d * (X[line] - X[nxt])).sum())
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
            o, i_, K = X[line] + thick * N[line], X[line], len(line)
            q = np.stack([k, k + 1, k + 1 + K, k + K], 1)
            j = k[len(k) // 2]
            q = q[:, ::-1] if np.cross(o[j + 1] - o[j], i_[j] - o[j]) @ d[j] < 0 else q
            w = U1[s] + 0
            out.append(dict(pos=np.r_[o, i_], nrm=np.r_[d, d], uv0=np.r_[U0[s], U0[s]], uv1=np.r_[w, w + thick], tri=np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), material=material, name=n + "_rim"))
    return out


def blazer_layout(P, pad=8):
    """Every piece with its own place (Part 4 mirrored back and sleeves), so folds and their occlusion may differ left and right."""
    lo = {n: x.min((0, 1)) for n, x in P["flat"].items()}
    size = {n: x.max((0, 1)) - lo[n] for n, x in P["flat"].items()}
    top, low = ("front_right", "front_left", "back_right", "back_left"), ("sleeve_right", "sleeve_left", "stand")
    d = min((PX - 3 * pad) / (max(size[n][1] for n in top) + max(size[n][1] for n in low)), (PX - 6 * pad) / max(sum(size[n][0] for n in r) for r in (top, low)))
    L, y = {}, pad
    for r in (top, low):
        x = pad
        for n in r:
            L[n] = dict(x=float(x), y=float(y), density=float(d), lo=lo[n], hi=lo[n] + size[n])
            x += size[n][0] * d + pad
        y += max(size[n][1] for n in r) * d + pad
    return L


def texel_points(atlas, L, px, names):
    f, _, far = atlas.lookup(px)
    piece = np.where(far < 14, atlas.piece[f], -1)
    for k, n in enumerate(names):
        i = np.flatnonzero(piece == k)
        yield n, i, fi.from_px(L, n, (np.stack([i % px, i // px], 1) + 0.5) * (fi.TEX / px))


def heather(px, seed, along=5.0, across=0.7):
    """Lighter and darker fibres spun into warp and weft: threads about 1 mm wide and up to 1 cm long. Zero mean, unit variance."""
    from scipy.ndimage import gaussian_filter
    rng, n = np.random.default_rng(seed), 0
    for sig, k in (((along, across), 1.0), ((across, along), 0.8), ((0.55, 0.55), 0.55)):
        q = gaussian_filter(rng.normal(0, 1, (px, px)).astype(np.float32), sig, mode="wrap")
        n = n + k * q / q.std()
    return np.clip(n / n.std(), -2.6, 2.6)


def mottled(med, px=PX, amount=0.012, seed=4):
    """Slight uneven dye, a few centimetres wide: no cloth is one flat number, and nothing of the photo's own shading comes along."""
    rng = np.random.default_rng(seed)
    n = sum(a * np.asarray(Image.fromarray(rng.normal(0, 1, (k, k)).astype(np.float32)).resize((px, px), Image.BICUBIC)) for k, a in ((40, 1.0), (110, 0.7)))
    return fi.to_linear(np.asarray(med)) * (1 + amount * n)[..., None]


def blazer_base(P, L, S, b, med):
    atlas = fi.Atlas(P, b.dev, L)
    lin, shade = mottled(med).reshape(-1, 3), np.zeros(PX * PX, np.float32)
    for n, i, x in texel_points(atlas, L, PX, P["ids"]):
        if n in ("back_right", "sleeve_right"):
            shade[i] = jf.seams(None, P, n.replace("right", "left"), x * [-1, 1], S, b.dev)
        else:
            shade[i] = jf.seams(None, P, n, x, S, b.dev)
        if n == "front_left":                                                                 # worked buttonholes where the photo has them: a slit with a row of thread around it
            for h in jf.BUTTONHOLES:
                c = S.photo(np.array(h), n)
                d = fi.polyline_distance(x, c + np.array([[-0.0095, 0.0012], [0.0095, -0.0012]]), b.dev)
                shade[i] = np.maximum(shade[i], np.maximum(1.6 * np.exp(-(d / 0.00055) ** 2), 0.35 * np.exp(-((d - 0.0017) / 0.0007) ** 2)))
    return fi.to_srgb(np.clip(lin * (1 - 0.40 * shade[:, None]), 0, 1)).reshape(PX, PX, 3), shade.reshape(PX, PX)


def trouser_base(P, L, b, med):
    atlas = fi.Atlas(P, b.dev, L)
    lin, shade = (mottled(med, seed=9) * (1 + HEATHER * heather(PX, 9))[..., None]).reshape(-1, 3), np.zeros(PX * PX, np.float32)
    line, s = lambda d, w: np.exp(-(d / w) ** 2), P["size"]
    for n, i, x in texel_points(atlas, L, PX, P["ids"]):
        to = lambda a: fi.polyline_distance(x, np.asarray(a), b.dev)
        g = P["flat"][n]
        if n == "band":
            o = 0.55 * line(x[:, 1], 0.0009)
            o = np.maximum(o, 0.35 * line(x[:, 1] - 0.003, 0.0005))
            o = np.maximum(o, 0.7 * line(x[:, 0] + 0.012, 0.0009))                            # end of the waistband at the fly
        else:
            o = np.maximum(0.60 * line(to(g[:, -1]), 0.0010), 0.50 * line(to(g[:, 0]), 0.0010))
            o = np.maximum(o, 0.55 * line(x[:, 1], 0.0009))
            o = np.maximum(o, 0.30 * line(x[:, 1] + s["length"] - 0.038, 0.0007))             # blind hem
            if n.startswith("front"):
                sg = 1 if n == "front_left" else -1
                d = np.linspace(0.004, 0.165, 40)
                e = np.interp(d, P["depth"], P["x"]["front"][:, -1]) - 0.040 * (1 - d / 0.165)
                q = to(np.stack([sg * e, -d], 1))
                o = np.maximum(o, np.maximum(0.85 * line(q, 0.0011), 0.25 * line(q - 0.006, 0.0005)))      # slanted side pocket
                if sg > 0:
                    fly = np.array([[0.034, 0], [0.034, -0.105], [0.030, -0.125], [0.018, -0.142], [0.002, -0.150]])
                    o = np.maximum(o, 0.40 * line(to(jp.arc(fly, 60)), 0.0007))
            else:
                x0 = 0.1109 * (-1 if n == "back_right" else 1)
                w = np.sign(g[0, -1, 0]) * 0.1109
                o = np.maximum(o, 0.95 * line(to([[w - 0.063, -0.0920], [w + 0.063, -0.0920]]), 0.0014))   # mouth of the double-welt pocket
                o = np.maximum(o, 0.5 * line(to([[w, -0.004], [w, -0.0850]]), 0.0008))        # waist dart
        shade[i] = o
    return fi.to_srgb(np.clip(lin * (1 - 0.40 * shade[:, None]), 0, 1)).reshape(PX, PX, 3), shade.reshape(PX, PX)


def main():
    t0 = time.time()
    b = dr.Bench(co.GATE1)
    od.soften()
    S = {k: np.load(f"{co.STATES}/{n}_finished.npz") for k, n in (("tee", "top_tucked"), ("trousers", "bottom_over_tucked_top"), ("blazer", "jacket_over_tucked"))}
    f, k = b.meta["top"]["front"], b.meta["top"]["back"]
    b3 = od.jacket_bench()
    P = {"tee": tp.build(2, f["hem_width"] / f["chest_width"], k["chest_width"] / f["chest_width"]), "trousers": tr.build(2), "blazer": jp.build(b3.form(), b3.lm["joints"], 2)}
    X, N, F = ({q: S[q][n] for q in S} for n in ("vertices", "normals", "triangles"))
    thick = {"tee": dr.TEE_T, "trousers": dr.BOTTOM_T, "blazer": d3.JACKET_T}
    med = {q: fi.to_srgb(fi.to_linear(np.array(b.presets[p]["pbr"]["fabric_srgb"])) * UNDER_SHEEN[q]) for q, p in (("trousers", "bottom"), ("blazer", "jacket"))}
    L = {"tee": fi.tee_layout(P["tee"]), "trousers": fi.trouser_layout(P["trousers"]), "blazer": blazer_layout(P["blazer"])}
    uv0 = {q: (lambda n, q=q: fi.to_px(L[q], n, P[q]["flat"][n]) / fi.TEX) for q in P}
    uv1 = {q: (lambda n, q=q: P[q]["flat"][n] * [1, -1]) for q in P}
    fixed = {"trousers": de.trousers(P["trousers"], X["trousers"], N["trousers"], b.dev), "blazer": de.blazer(P["blazer"], X["blazer"], N["blazer"], b.dev)}
    det, box = {}, {}
    for q in fixed:
        det[q], box[q] = de.as_parts(fixed[q], f"{q}_details", f"{q}_horn")
    outer = {q: shell_parts(P[q], X[q], N[q], thick[q], uv0[q], uv1[q], P[q]["ids"], {"tee": "tee_jersey"}.get(q, f"{q}_twill")) for q in P}
    for p in outer["tee"]:
        p["material"] = "tee_rib" if p["name"] == "rib" else "tee_jersey"
    inner = {q: shell_parts(P[q], X[q], N[q], thick[q], uv0[q], uv1[q], P[q]["ids"], None, 2, {"tee": "tee_inside", "trousers": "trousers_inside", "blazer": "blazer_lining"}[q]) for q in P}
    edge = {q: rims(P[q], X[q], N[q], thick[q], uv0[q], uv1[q], {"tee": "tee_rib"}.get(q, f"{q}_twill")) for q in P}
    solid = [(p["pos"], p["tri"]) for q in P for p in outer[q]] + [(X[q], F[q]) for q in P] + [(p["pos"], p["tri"]) for q in det for p, _ in det[q]]
    # --- occlusion with everything worn
    im, info, rng = {}, {}, {}
    for q in P:
        ao, cloth = sh.bake_ao(outer[q], solid, b.dev, floor=0.12 if q == "tee" else 0.28)
        ai, _ = sh.bake_ao(inner[q], solid, b.dev, size=1024, wide=0.16, near=0.02, gain=1.2, floor=0.30)
        info[f"{q}_ao_p1_p5_p50"] = np.percentile(ao[cloth], [1, 5, 50]).round(3).tolist()
        im[f"{q}_ao"], im[f"{q}_ao_inside"] = ao, sh.image(ai, "jpeg", 88)
    for q in det:
        a, _ = sh.bake_ao([p for p, wall in det[q] if not wall], solid, b.dev, size=1024, bleed=4)
        im[f"{q}_details_ao"] = sh.image(de.draw_holes(a, box[q], 1024), "jpeg", 93)
    # --- colour
    base, ink, shade = te.base_colour(b, P["tee"], fi.Atlas(P["tee"], b.dev, L["tee"]))
    im["tee_ao"] = sh.image(im["tee_ao"] * (1 - 0.30 * shade), "jpeg", 93)
    im["tee_base_color"] = sh.image(base)
    im["tee_sheen"] = sh.image(np.repeat((1 - (1 - te.SHEEN_INK) * ink[::2, ::2])[..., None], 3, 2), "jpeg", 90)
    surf = jf.Surface(P["blazer"], X["blazer"], N["blazer"])
    for q, (c, s) in (("trousers", trouser_base(P["trousers"], L["trousers"], b, med["trousers"])), ("blazer", blazer_base(P["blazer"], L["blazer"], surf, b, med["blazer"]))):
        im[f"{q}_base_color"] = sh.image(c, "jpeg", 90) if q == "trousers" else sh.image(c, colours=256)
        im[f"{q}_ao"] = sh.image(im[f"{q}_ao"] * (1 - 0.35 * s), "jpeg", 93)
    info["tee_base_max"] = round(float(base.max()), 4)
    # --- inner faces behind the outer ones, then only what can be seen
    groups = {}
    for q in P:
        extra = [p for p, _ in det.get(q, [])]
        info[f"{q}_inner"] = te.tuck_behind(inner[q], outer[q], b.dev)
        full = outer[q] + inner[q] + edge[q] + extra
        groups[q] = sh.seen(full, solid, b.dev)
        info[f"{q}_triangles_all_seen"] = [sum(len(p["tri"]) for p in g) for g in (full, groups[q])]
    for q, kinds in (("tee", ("jersey", "rib")), ("trousers", ("twill_trouser",)), ("blazer", ("twill_blazer",))):
        for w in kinds:
            im.update({f"{w}_{m}": v for m, v in sh.weave(w).items()})
    lin = lambda c: fi.to_linear(np.asarray(c))
    FAB = lin(te.FABRIC)
    lum = 116 * np.cbrt(FAB @ [0.2126, 0.7152, 0.0722]) - 16
    M = sh.material
    tw = {"trousers": ("twill_trouser", wv.TWILL["trouser"]["repeat"], 1.15, 0.86), "blazer": ("twill_blazer", wv.TWILL["blazer"]["repeat"], 1.15, 0.85)}
    mats = [M("tee_jersey", base="tee_base_color", ao="tee_ao", ao_strength=0.88, tile="jersey", repeat=wv.KNIT["repeat"], normal_scale=1.35, sheen=te.SHEEN, sheen_tex="tee_sheen"),
            M("tee_rib", base="tee_base_color", ao="tee_ao", ao_strength=0.88, tile="rib", repeat=wv.RIB["repeat"], normal_scale=1.0, sheen=te.SHEEN),
            M("tee_inside", factor=FAB * ((lum * te.INSIDE + 16) / (lum + 16)) ** 3, ao="tee_ao_inside", ao_strength=0.85, tile="jersey", repeat=wv.KNIT["repeat"], normal_scale=0.9, sheen=(0.12,) * 3)]
    for q, (t, rep, ns, st) in tw.items():
        mats += [M(f"{q}_twill", base=f"{q}_base_color", ao=f"{q}_ao", ao_strength=st, tile=t, repeat=rep, normal_scale=ns, sheen=SHEEN[q]),
                 M(f"{q}_details", factor=lin(med[q]), ao=f"{q}_details_ao", ao_strength=st, tile=t, repeat=rep, normal_scale=ns, sheen=SHEEN[q]),
                 M(f"{q}_horn", factor=HORN[q], ao=f"{q}_details_ao", ao_strength=0.90, rough=0.25, specular=1.0)]
    mats += [M("trousers_inside", factor=lin(med["trousers"]) * 0.7, ao="trousers_ao_inside", ao_strength=0.85, tile="twill_trouser", repeat=tw["trousers"][1], normal_scale=0.8, sheen=(0.1,) * 3),
             M("blazer_lining", factor=lin(b.presets["jacket"]["lining"]["base_color_srgb"]), ao="blazer_ao_inside", ao_strength=0.85, rough=0.38, sheen=(0.0,) * 3, specular=0.9)]
    out = sh.write(f"{co.OUT}/outfit_plain.glb", "track_c_3layer", groups, mats, im)
    r = dict(info, export_sec=round(time.time() - t0, 1), details_px_per_mm={q: round(next(iter(v.values()))["density"] / 1000, 2) for q, v in box.items()}, **out)
    json.dump(r, open(f"{co.OUT}/outfit_export.json", "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
