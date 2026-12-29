#!/usr/bin/env python3
"""Known-answer tests of the garment metrics. Run on the H200: render-python tests/test_garment_metrics.py [--out-json f]"""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "garment", "remote"))
import garment_common as gc  # noqa: E402
import verify_garment_metrics as vm  # noqa: E402

results, failed = {}, []


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value)
    failed.extend([] if ok else [name])


for preset in ("base", gc.MAX_KEY):
    b = gc.BodyPreset(preset)
    trunk = np.isin(b.dom, [b.joint_names.index(n) for n in ("hips", "spine_1", "spine_2", "spine_3")]) & (b.v[:, 2] < 1.30)
    trunk &= b.v[:, 2] > 0.80  # in the crotch crease a plain offset really enters the opposite skin (0.03 mm on max)
    q = b.quads[trunk[b.quads].all(1)]
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    off = lambda d: b.v + b.n * np.broadcast_to(d, len(b.v))[:, None]
    run = lambda v, tri=t, mask=None: vm.clipping(b, v, tri, mask)
    r = run(off(0.006))
    check(f"{preset}: +6 mm offset is 0.0 %", r["clipping_pct"] == 0.0 and r["coverage_band_vertices"] > 1000, r["clipping_pct"])
    r = run(off(0.006), t[:, ::-1])
    check(f"{preset}: +6 mm offset with flipped normals is 0.0 %", r["clipping_pct"] == 0.0, r["clipping_pct"])
    n = len(b.v)
    shell = np.concatenate([off(0.004), off(0.0055)]), np.concatenate([t[:, ::-1], t + n])
    r = run(*shell)
    check(f"{preset}: solid 4-5.5 mm shell is 0.0 %", r["clipping_pct"] == 0.0, r["clipping_pct"])
    r = run(off(-0.005))
    check(f"{preset}: -5 mm offset is > 5 %", r["clipping_pct"] > 5, r["clipping_pct"])
    # Push a belly patch 5 mm into the body. Expected share = patch vertices / covered vertices, counted independently.
    c = b.v[np.unique(q)]
    front = c[np.argmin(c[:, 1] + 10 * np.abs(c[:, 2] - 1.02))]
    patch = np.linalg.norm(b.v - front, axis=1) < 0.07
    r = run(off(np.where(patch, -0.005, 0.006)))
    want = 100 * np.isin(np.unique(q), np.flatnonzero(patch)).sum() / len(np.unique(q))
    check(f"{preset}: partial penetration matches the constructed share", want > 0.3 and abs(r["clipping_pct"] - want) < max(0.35 * want, 0.3),
          {"measured": r["clipping_pct"], "constructed": round(float(want), 4), "depth_mm": r["max_penetration_mm"]})
    ring = np.linalg.norm(b.v - front, axis=1) < 0.09
    r = run(off(np.where(patch, -0.005, 0.006)), mask=np.flatnonzero(ring))
    check(f"{preset}: masked patch is excluded but still reported", r["clipping_pct"] == 0.0 and r["clipping_pct_without_mask"] > 0.3,
          [r["clipping_pct"], r["clipping_pct_without_mask"]])

# Side seam: colour the front half and the back half of an offset garment, split by the body normal, not by the metric's seam.
b = gc.BodyPreset("base")
arms = np.isin(b.dom, [i for i, n in enumerate(b.joint_names) if "hand" in n or n in ("neck", "head")])
sel = ~arms & (b.v[:, 2] > 0.5)
q = b.quads[sel[b.quads].all(1)]
t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
v = b.v + 0.006 * b.n
p, _, k = vm.surface_samples(v, t, np.zeros((len(t), 3, 2)))
A, B = np.array([60.0, -8, 10]), np.array([52.0, -4, 14])
front = (b.n[t[k]].mean(1)[:, 1] < 0)[:, None]
true = float(vm.delta_e_2000(A, B))
got = vm.side_seam(b, v, t, p, np.where(front, A, B))
check("side seam: two-tone garment gives the constructed delta E", abs(got["side_seam_delta_e"] - true) < 0.1 * true, {"measured": got["side_seam_delta_e"], "constructed": round(true, 3)})
got = vm.side_seam(b, v, t, p, np.tile(A, (len(p), 1)))
check("side seam: uniform garment is 0", got["side_seam_delta_e"] == 0, got["side_seam_delta_e"])
sleeve = np.array(["arm" in b.joint_names[j] or "elbow" in b.joint_names[j] for j in b.dom[t[k][:, 0]]])[:, None]
got = vm.side_seam(b, v, t, p, np.where(sleeve & ~front, B, A))
check("side seam: a difference on the sleeves only is ignored", got["side_seam_delta_e"] < 0.1 * true, got["side_seam_delta_e"])

flags = lambda s: vm.license_tags([{"name": "x", "license": s}])[0]["flags"]
check("licence flags", flags("CC BY-NC-4.0") == ["NC"] and flags("CC-BY-NC-SA-4.0") == ["NC"] and flags("Tencent Hunyuan Community") == ["Korea-excluded"]
      and flags("not valid in the EU, UK and excluding South Korea") == ["Korea-excluded"]
      and flags("Apache-2.0") == flags("NCSA") == flags("BSD-3-Clause-Clear") == flags("MIT") == [] and flags("") == ["license-missing"], "ok")

with tempfile.TemporaryDirectory() as d:
    os.makedirs(f"{d}/home/.cache"), os.makedirs(f"{d}/tmp"), os.makedirs(f"{d}/inputs/a")
    open(f"{d}/home/.bashrc", "w").close()
    c = {"quality_and_runtime_gates": {"forbidden_external_paths": [f"{d}/home/.cache/huggingface"]}}
    sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    json.dump({"home_tree": [".cache", ".bashrc"], "sha256": {".bashrc": sha}, "own_files_in_tmp": [], "own_files_in_var_tmp": []}, open(f"{d}/b.json", "w"))
    iso = lambda: vm.isolation(c, f"{d}/home", f"{d}/b.json", (f"{d}/tmp",))[0]
    seq = [iso()]
    os.makedirs(f"{d}/home/.cache/huggingface")
    seq.append(iso())
    os.rmdir(f"{d}/home/.cache/huggingface")
    open(f"{d}/tmp/stray", "w").close()
    seq.append(iso())
    os.remove(f"{d}/tmp/stray")
    open(f"{d}/home/.bashrc", "w").write("x")
    seq.append(iso())
    check("isolation: clean, forbidden cache, stray temp file, edited .bashrc", seq == [True, False, False, False], seq)
    n0 = vm.temp_residuals(f"{d}/inputs")[0]
    open(f"{d}/inputs/a/photo.png", "w").close()
    check("temp input residuals are counted", (n0, vm.temp_residuals(f"{d}/inputs")[0]) == (0, 1), [n0, 1])

if "--out-json" in sys.argv:
    with open(sys.argv[sys.argv.index("--out-json") + 1], "w") as f:
        json.dump({"failed": failed, "checks": results}, f, indent=1)
print(f"{len(results) - len(failed)}/{len(results)} checks ok")
sys.exit(bool(failed))
