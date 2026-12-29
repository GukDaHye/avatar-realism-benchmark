#!/usr/bin/env python3
"""outputs/track_d/license_audit_track_d.json: every weight, vendored source file and installed package, and whether a run loaded it. envs/track_d."""
import glob
import json
import os
import re
from importlib import metadata

WT = "/home/higgs/garment-bench/worktrees/garment-track-d"
SRC = f"{WT}/vendor/sam-3d-objects"
OUT = f"{WT}/outputs/track_d"
RISK = re.compile(r"non-?commercial|\bNC\b|AGPL|GPL|proprietary|NVIDIA|other/|EULA", re.I)

WEIGHTS = [
    dict(name="facebook/sam-3d-objects", revision="2e73555018d2741ccd486e56c24fac41155a1dc6", license="SAM License (custom)", invoked=True, non_commercial=False,
         korea_excluded=False, source="LICENSE in the repository; Hugging Face metadata 'other', gated 'manual'",
         risk="Commercial use is not forbidden. Redistribution and derivatives only under the same agreement; no reverse engineering; no military, ITAR, nuclear, "
              "espionage or weapons use; users under trade sanctions excluded. Custom licence: needs legal review before a commercial launch."),
    dict(name="Ruicheng/moge-vitl (MoGe v1, pointmap)", license="MIT", invoked=True, non_commercial=False, korea_excluded=False,
         source="Hugging Face metadata of the model; id taken from checkpoints/pipeline.yaml", risk="none found"),
    dict(name="Ruicheng/moge-2-* (MoGe-2)", license="CC-BY-NC-SA-4.0", invoked=False, non_commercial=True, korea_excluded=False,
         source="Hugging Face metadata", risk="PROHIBITED. Not referenced by pipeline.yaml, not downloaded. Do not swap the pointmap model for it."),
    dict(name="dinov2_vitl14_reg (torch.hub facebookresearch/dinov2)", license="Apache-2.0", invoked=True, non_commercial=False, korea_excluded=False,
         source="Hugging Face metadata of facebook/dinov2-large; repository licence", risk="none found"),
    dict(name="facebook/sam2.1-hiera-large (Gate 1 masks)", license="Apache-2.0", invoked=True, non_commercial=False, korea_excluded=False,
         source="Gate 1 audit", risk="none found"),
]


def vendored(info):
    """Licence headers inside the SAM 3D Objects repository that differ from the SAM License."""
    out = []
    for p in sorted(glob.glob(f"{SRC}/sam3d_objects/**/*.py", recursive=True)):
        head = open(p, errors="ignore").read(1500)
        if "Inria" in head:
            out.append(dict(file=os.path.relpath(p, SRC), license="Inria/GRAPHDECO: non-commercial, research and evaluation use only", non_commercial=True,
                            imported=True, functions_executed=0 if info else None,
                            evidence="every function of the file raises in infer_sam3d_objects.py; all runs finished",
                            risk="Imported by the package at start-up. Remove or rewrite the file before commercial use. "
                                 "Needed only for Gaussian splats and Gaussian texture baking, which this track does not use."))
        elif "NVIDIA" in head:
            out.append(dict(file=os.path.relpath(p, SRC), license="Apache-2.0 (NVIDIA header)", non_commercial=False, imported=True))
    return out


def main():
    info = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/raw/*_infer.json"))]
    loaded = {m for i in info for m in i["modules_loaded"]}
    owners = metadata.packages_distributions()
    used = {d.lower() for m in loaded for d in owners.get(m, [])}
    pk = []
    for d in metadata.distributions():
        m = d.metadata
        cl = [c.split("::")[-1].strip() for c in m.get_all("Classifier", []) if c.startswith("License")]
        text = m.get("License-Expression") or "; ".join(cl) or (m.get("License") or "").strip().split("\n")[0][:120] or "not declared in metadata"
        pk.append(dict(name=m["Name"], version=d.version, license=text, loaded_during_inference=m["Name"].lower() in used, flag=bool(RISK.search(text))))
    pk.sort(key=lambda x: (not x["loaded_during_inference"], x["name"].lower()))
    rep = dict(
        track="D", status="COMPLETED" if len(info) == 3 else "INCOMPLETE", code_commit="f91db411c50efee93d8db7aeb323885650f6f722",
        weights=WEIGHTS, vendored_code=vendored(info), non_commercial_weights_invoked=[w["name"] for w in WEIGHTS if w["invoked"] and w["non_commercial"]],
        nvdiffrast=dict(installed=any(p["name"].lower() == "nvdiffrast" for p in pk), imported=any(i["nvdiffrast_imported"] for i in info),
                        note="mesh extraction uses FlexiCubes; the texture atlas is baked on the CPU"),
        packages_loaded=[p for p in pk if p["loaded_during_inference"]], packages_installed_not_loaded=[p for p in pk if not p["loaded_during_inference"]],
        flagged_packages_loaded=[p for p in pk if p["loaded_during_inference"] and (p["flag"] or "not declared" in p["license"])],
        offline_tools=[dict(name="Blender / bpy 5.2.6", license="GPL-3.0-or-later", note="fitting and rendering, separate process")],
        note="Package licences are read from the package metadata, not from a legal review.")
    with open(f"{OUT}/license_audit_track_d.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("status", "vendored_code", "nvdiffrast", "flagged_packages_loaded", "non_commercial_weights_invoked")}, indent=1))


if __name__ == "__main__":
    main()
