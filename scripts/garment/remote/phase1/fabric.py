"""Fabric materials inside the contract bounds: tileable weave (base colour, roughness, normal) and Principled setup.

The weave tiles live on the UV layer "FabricUV" (metres). A photo or model texture lives on the original atlas layer.
"""
import json
import os

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FABRIC_UV = "FabricUV"
# Middle of every contract range (specs/garment_contract.json); tile = size of one texture repeat in metres.
FABRICS = {
    "wool_blazer": dict(rough=0.83, spec=0.24, sheen=0.45, sheen_rough=0.66, tile=0.032, yarns=64, twill=True, fallback=[(0.036, 0.039, 0.062)]),
    "tweed_skirt": dict(rough=0.88, spec=0.21, sheen=0.58, sheen_rough=0.72, tile=0.048, yarns=64, twill=True, fallback=[(0.60, 0.55, 0.48), (0.20, 0.18, 0.16)]),
    "cotton_shirt": dict(rough=0.81, spec=0.25, sheen=0.42, sheen_rough=0.65, tile=0.036, yarns=64, twill=False, fallback=[(0.46, 0.53, 0.50)]),
}


def check_contract(contract, fabric):
    r, f = contract["pbr_fabric_standards"]["fabrics"][fabric], FABRICS[fabric]
    for k, b in (("rough", "roughness_range"), ("spec", "specular_ior_level"), ("sheen", "sheen_weight"), ("sheen_rough", "sheen_roughness")):
        if not r[b][0] <= f[k] <= r[b][1]:
            raise SystemExit(f"{fabric}: {k}={f[k]} is outside the contract range {r[b]}")


def cloth_colours(cutout_png, fabric):
    """sRGB yarn colours measured on the de-lit cutout; tweed gives a light and a dark yarn."""
    if not cutout_png or not os.path.isfile(cutout_png):
        return FABRICS[fabric]["fallback"], "fallback"
    im = bpy.data.images.load(cutout_png)
    im.alpha_mode = "CHANNEL_PACKED"
    px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    px = px.reshape(-1, 4)
    px = px[px[:, 3] > 0.99][::7, :3]
    y = px @ [0.2126, 0.7152, 0.0722]
    if fabric == "tweed_skirt":
        a, b = np.quantile(y, [0.35, 0.65])
        return [tuple(px[y > b].mean(0)), tuple(px[y < a].mean(0))], "cutout"
    return [tuple(np.median(px, 0))], "cutout"


def weave(fabric, colours, size=1024):
    """Returns base colour (sRGB), roughness and tangent normal of one tile."""
    f = FABRICS[fabric]
    n = f["yarns"]
    y, x = np.mgrid[0:size, 0:size] / size * n
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    over = (ix + iy) % 4 < 2 if f["twill"] else (ix + iy) % 2 == 0  # warp on top
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    h = np.where(over, np.cos(np.pi * fx), np.cos(np.pi * fy))
    rng = np.random.default_rng(3)
    jitter = np.where(over, rng.normal(0, 1, n)[ix], rng.normal(0, 1, n)[iy])
    fuzz = rng.normal(0, 1, (size, size))
    k = np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None] ** 2
    fuzz = np.fft.ifft2(np.fft.fft2(fuzz) * np.exp(-k * 400)).real
    fuzz /= fuzz.std()
    c = np.array(colours, float)
    if len(c) == 2:  # houndstooth: 4 light and 4 dark yarns in both directions of a 2/2 twill
        rgb = c[(np.where(over, ix, iy) // 4) % 2]
    else:
        rgb = np.broadcast_to(c[0], (size, size, 3))
    amp = {"wool_blazer": 0.16, "tweed_skirt": 0.10, "cotton_shirt": 0.09}[fabric]
    tone = 1 + amp * (h - h.mean()) + 0.03 * jitter + 0.035 * fuzz
    g = [np.roll(h, -1, a) - np.roll(h, 1, a) for a in (1, 0)]
    s = {"wool_blazer": 0.45, "tweed_skirt": 0.7, "cotton_shirt": 0.7}[fabric] * size / n / 6
    h = h + 0.12 * fuzz  # fibres
    g = [np.roll(h, -1, a) - np.roll(h, 1, a) for a in (1, 0)]
    nrm = np.dstack([-g[0] * s, -g[1] * s, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    rough = np.clip(f["rough"] - 0.03 * (h - h.mean()) + 0.006 * fuzz, 0, 1)
    return np.clip(rgb * tone[..., None], 0, 1), rough, nrm * 0.5 + 0.5


def image(name, arr, srgb):
    h, w = arr.shape[:2]
    im = bpy.data.images.new(name, w, h)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = arr if arr.ndim == 3 else arr[..., None]
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def file_image(path, srgb):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    im.pack()
    return im


def adapt_roughness(im, fabric, bounds):
    """Model roughness -> contract range: its median moves to the fabric value, its variation is kept and clipped. Returns image, facts."""
    w, h = im.size
    px = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(px)
    r = px.reshape(h, w, im.channels)[..., 1]
    q = np.quantile(r[::4, ::4], [0.05, 0.5, 0.95])
    lo, hi = bounds
    out = np.clip(FABRICS[fabric]["rough"] + np.clip(r - q[1], -0.08, 0.08) * 0.75, lo, hi)
    new = image(im.name + "_adapted", np.dstack([np.ones_like(out), out, np.zeros_like(out)]), False)
    return new, {"native_p5_p50_p95": q.round(3).tolist(), "adapted_p5_p50_p95": np.quantile(out[::4, ::4], [0.05, 0.5, 0.95]).round(3).tolist()}


def add_weave(mat):
    """Blender material only: weave relief on top of an atlas normal map. glTF has one normal texture, so the web file keeps the atlas map."""
    nt = mat.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    atlas = b.inputs["Normal"].links[0].from_node
    im = next(i for i in bpy.data.images if i.name == f"{mat.name}_normal")
    t, u, nm = N("ShaderNodeTexImage"), N("ShaderNodeUVMap"), N("ShaderNodeNormalMap")
    t.image, u.uv_map, nm.uv_map = im, FABRIC_UV, FABRIC_UV
    L(u.outputs[0], t.inputs["Vector"]), L(t.outputs["Color"], nm.inputs["Color"])
    add, sub, geo, norm = N("ShaderNodeVectorMath"), N("ShaderNodeVectorMath"), N("ShaderNodeNewGeometry"), N("ShaderNodeVectorMath")
    sub.operation, norm.operation = "SUBTRACT", "NORMALIZE"
    L(atlas.outputs[0], add.inputs[0]), L(nm.outputs[0], add.inputs[1]), L(add.outputs[0], sub.inputs[0]), L(geo.outputs["Normal"], sub.inputs[1])
    L(sub.outputs[0], norm.inputs[0]), L(norm.outputs[0], b.inputs["Normal"])


def make(name, fabric, atlas_uv, base=None, normal=None, colours=None, orm=None):
    """base, normal, orm: images on the atlas layer (photo projection or model texture); otherwise the weave tile is used."""
    f = FABRICS[fabric]
    col, rough, nrm = weave(fabric, colours or f["fallback"])
    m = bpy.data.materials.new(name)
    m.use_backface_culling = False
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in {"Metallic": 0.0, "Specular IOR Level": f["spec"], "Sheen Weight": f["sheen"], "Sheen Roughness": f["sheen_rough"]}.items():
        b.inputs[k].default_value = v
    # Fibre fuzz has the colour of the yarn; white sheen would wash dark navy out to grey.
    lin = np.mean(colours or f["fallback"], 0).astype(float) ** 2.2
    b.inputs["Sheen Tint"].default_value = (*np.sqrt(lin), 1.0)

    def tex(im, uv, tile=None):
        t, u = N("ShaderNodeTexImage"), N("ShaderNodeUVMap")
        t.image, u.uv_map = im, uv
        L(u.outputs[0], t.inputs["Vector"])
        return t.outputs["Color"]
    # FabricUV is stored in tile units, so no Mapping node (and no KHR_texture_transform) is needed.
    L(tex(base, atlas_uv) if base else tex(image(f"{name}_base_color", col, True), FABRIC_UV), b.inputs["Base Color"])
    sep, nm = N("ShaderNodeSeparateColor"), N("ShaderNodeNormalMap")
    L(tex(orm, atlas_uv) if orm else tex(image(f"{name}_orm", np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)]), False), FABRIC_UV), sep.inputs[0])
    L(sep.outputs["Green"], b.inputs["Roughness"])
    nm.uv_map = atlas_uv if normal else FABRIC_UV
    if normal:
        image(f"{name}_normal", nrm, False).use_fake_user = True  # for add_weave
    L(tex(normal, atlas_uv) if normal else tex(image(f"{name}_normal", nrm, False), FABRIC_UV), nm.inputs["Color"])
    L(nm.outputs[0], b.inputs["Normal"])
    return m


def contract():
    for p in (os.path.join(HERE, "..", "..", "..", "..", "specs", "garment_contract.json"),):
        with open(p) as f:
            return json.load(f)
