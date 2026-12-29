#!/usr/bin/env python3
"""Local, stdlib only: final_glbs/, nvdiffrast_audit.json, license_audit_track_a.json and summary.json from the pulled Track A outputs. No verdict.
  python3 scripts/garment/track_a/build_report.py"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
O = f"{ROOT}/outputs/track_a"
load = lambda p: json.load(open(f"{O}/{p}"))
SETS, GARMENTS = ("mode1_1024", "mode1_1536", "mode2"), ("blazer", "skirt", "shirt")


def dump(name, x):
    with open(f"{O}/{name}", "w") as f:
        json.dump(x, f, indent=1, ensure_ascii=False)


runs = load("nvdiffrast_audit_runs.json")
tel = {r: load(f"telemetry/{r}.json") for r in ("1024", "1536")}
free = all(not t["child_stats"]["nvdiff_modules_loaded"] and not t["child_stats"]["cubvh_library_loaded"] for t in tel.values())
NVDR = "Nvidia Source Code License (1-Way Commercial): use by others than NVIDIA only non-commercially, i.e. research or evaluation (section 3.3)"
dump("nvdiffrast_audit.json", {
    "question": "Can TRELLIS.2 inference and O-Voxel mesh/PBR extraction run without nvdiffrast and nvdiffrec?",
    "inference_needs_nvdiffrast": False, "inference_needs_nvdiffrec": False,
    "import_note": "o_voxel/__init__.py imports o_voxel/postprocess.py, which imports nvdiffrast at module level. As shipped, inference therefore fails at import without nvdiffrast although it never calls it. "
                   "run_trellis2.py puts an empty module in sys.modules for o_voxel.postprocess; the vendor source is unchanged.",
    "official_to_glb_needs_nvdiffrast": True,
    "official_to_glb_usage": "o_voxel/postprocess.py: RasterizeCudaContext, rasterize, interpolate, only to find the 3D point of every texel in the UV atlas",
    "nvdiffrec_usage": "trellis2/renderers/pbr_mesh_renderer.py only (preview video). Not used for inference or export.",
    "nvdiffrast_other_usage": ["trellis2/renderers/mesh_renderer.py", "trellis2/renderers/pbr_mesh_renderer.py", "trellis2/pipelines/trellis2_texturing.py (separate texturing pipeline)"],
    "second_non_commercial_dependency": {
        "component": "cuBVH inside CuMesh (third_party/cubvh, compiled into cumesh._cubvh)",
        "license": "LICENSE_NVIDIA: NVIDIA Source Code License for instant neural graphics primitives, research or evaluation use only",
        "hidden_because": "CuMesh and cubvh both carry an MIT LICENSE file; the NVIDIA licence is a second file in the submodule",
        "used_by": ["o_voxel.postprocess.to_glb (always)", "cumesh.remeshing.remesh_narrow_band_dc"], "used_by_inference": False,
        "import_note": "cumesh/__init__.py loads it unconditionally; run_trellis2.py replaces cumesh.bvh with an empty module, so the library is not loaded. It is still compiled by pip install; a commercial build should delete that extension from setup.py."},
    "free_path": {
        "worked": bool(free and runs["uv_bake_without_nvdiffrast"]["ok"]), "code": "scripts/garment/remote/track_a/uv_bake.py",
        "steps": ["distance volume around the O-Voxel vertices (PyTorch) + marching cubes (scikit-image)", "front and back depth maps (NumPy, OpenCV) to close gaps, then neck, hem and cuffs opened", "simplification (CuMesh core), UV charts (own conformal map, SciPy)",
                  "UV rasterizer (PyTorch) instead of nvdiffrast", "nearest surface point (SciPy KD-tree) instead of cuBVH", "PBR sampling from the O-Voxel volume (FlexGEMM grid_sample_3d)"],
        "used_for_all_track_a_results": free},
    "experiments": {k: v for k, v in runs.items() if k != "packages_loaded"},
    "measured_runs": {r: {k: t["child_stats"][k] for k in ("nvdiffrast_installed", "nvdiffrec_installed", "nvdiff_modules_loaded", "cubvh_library_loaded")} for r, t in tel.items()},
    "licenses": {"TRELLIS.2": "MIT", "DINOv3": "DINOv3 License (Meta, custom)", "o-voxel": "MIT", "cumesh": "MIT, but bundles cuBVH with NVIDIA non-commercial code", "flexgemm": "MIT",
                 "nvdiffrast 0.4.0": NVDR, "nvdiffrec (renderutils branch)": "NVIDIA Source Code License for nvdiffrec: research or evaluation only", "flash-attn 2.7.3": "BSD-3-Clause"}})

row = lambda name, lic, path, risk, note="": {"component": name, "license": lic, "on_path": path, "commercial_risk": risk, "note": note}
dump("license_audit_track_a.json", {
    "scope": "Track A inference, export, fitting. Licences were read from the LICENSE files of the versions used; this is an engineering audit, not legal advice.",
    "components": [
        row("microsoft/TRELLIS.2 code, O-Voxel", "MIT", True, "low"),
        row("microsoft/TRELLIS.2-4B weights", "MIT", True, "low", "commit af44b45f2e35a493886929c6d786e563ec68364d"),
        row("microsoft/TRELLIS-image-large ss_dec_conv3d_16l8 weights", "MIT", True, "low", "the sparse structure decoder comes from TRELLIS 1"),
        row("facebook/dinov3-vitl16-pretrain-lvd1689m", "DINOv3 License (Meta, 2025-08-19)", True, "medium", "Worldwide, royalty-free; no non-commercial clause and no Korea exclusion. No ITAR, military, nuclear, espionage or weapons use; the licence text must travel with redistributed weights; gated download."),
        row("facebook/sam2.1-hiera-large (Gate 1 masks)", "Apache-2.0", True, "low"),
        row("CuMesh core (imports xatlas, MIT)", "MIT", True, "low"),
        row("cuBVH in CuMesh", "MIT + NVIDIA instant-ngp licence (non-commercial)", False, "high if used", "Not loaded in any run here. Remove the extension from a commercial build."),
        row("FlexGEMM", "MIT", True, "low"),
        row("flash-attn 2.7.3", "BSD-3-Clause", True, "low"),
        row("nvdiffrast 0.4.0", NVDR, False, "high if used", "Only loaded in the separate audit run (evaluation)."),
        row("nvdiffrec", "NVIDIA Source Code License for nvdiffrec (non-commercial)", False, "high if used", "Never installed."),
        row("briaai/RMBG-2.0", "CC BY-NC 4.0", False, "prohibited", "Named in pipeline.json. Constructor replaced before loading; never downloaded."),
        row("CUDA runtime libraries in the PyTorch wheels", "NVIDIA CUDA Toolkit EULA", True, "low", "redistributable runtime parts"),
        row("Blender / bpy 5.2.6", "GPL-3.0-or-later", True, "medium", "Offline tool for fitting. Files it produces are not covered; shipping the scripts together with bpy is."),
        row("google/gnm-v4 body", "Apache-2.0", True, "low")],
    "python_packages_loaded": runs["packages_loaded"]})

os.makedirs(f"{O}/final_glbs", exist_ok=True)
summary = []
for s in SETS:
    for g in GARMENTS:
        m = load(f"{s}/{g}/verify/metrics.json")
        shutil.copy(f"{O}/{s}/{g}/{g}.glb", f"{O}/final_glbs/{g}_{s}.glb")
        x = m["extra_metrics"]
        keys = ("peak_vram_gb", "cold_start_sec", "warm_infer_sec", "raw_poly_count", "web_poly_count", "clipping_pct_base", "clipping_pct_max", "side_seam_delta_e", "roughness_median", "sheen_weight",
                "metallic_max", "temp_input_residuals", "isolation_clean", "license_flags", "missing_images")
        summary.append({"set": s, "garment": g, **{k: m[k] for k in keys}, "clipping_without_mask": {f"{f}_{b}": v["clipping_pct_without_mask"] for f, d in m["clipping_detail"].items() for b, v in d.items()},
                        "effective_resolution": x.get("effective_resolution"), "export_sec": x.get("export_sec"), "mode2": x.get("mode2"), "glb_mb": round(os.path.getsize(f"{O}/{s}/{g}/{g}.glb") / 1e6, 1)})
dump("summary.json", summary)
for r in summary:
    print({k: v for k, v in r.items() if k != "mode2"})
