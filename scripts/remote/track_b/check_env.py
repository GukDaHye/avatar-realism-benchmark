#!/usr/bin/env python3
"""Prove that .venv-sam3d can run SAM 3D Body on this GPU, without the gated weights.

Imports every module inference uses, runs real CUDA kernels, and pushes one tensor through the DINOv3 backbone
architecture with random weights (code path, dtype and VRAM only: it predicts nothing). Run under gpu_lock.sh.
"""
import argparse
import importlib
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "vendor", "sam-3d-body"))
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".cache", "torch"))
MODULES = ["torch", "torchvision", "pytorch_lightning", "roma", "timm", "yacs", "braceexpand", "detectron2",
           "detectron2._C", "detectron2.modeling", "moge.model.v2", "sam_3d_body", "sam_3d_body.models.meta_arch",
           "tools.build_detector", "tools.build_fov_estimator"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    out, errors = {"imports": {}}, []
    for m in MODULES:
        try:
            importlib.import_module(m)
            out["imports"][m] = "ok"
        except Exception as e:
            out["imports"][m] = f"{type(e).__name__}: {e}"
            errors.append(m)
    try:
        import torch
        out.update(torch=torch.__version__, cuda_build=torch.version.cuda, device=torch.cuda.get_device_name(0),
                   arch_list=torch.cuda.get_arch_list())
        x = torch.randn(1024, 1024, device="cuda")
        c = torch.nn.functional.conv2d(x[None, None], torch.ones(1, 1, 3, 3, device="cuda"))
        out["cuda_kernels_ok"] = bool(torch.isfinite((x @ x).sum() + c.sum()).item())
        import mhr  # noqa: F401
        errors.append("the 'mhr' package is installed: MHRHead would ignore the checkpoint's mhr_model.pt")
    except ImportError:
        out["mhr_package_absent"] = True
    except Exception:
        errors.append(traceback.format_exc())
    try:
        import torch
        net = torch.hub.load("facebookresearch/dinov3", "dinov3_vith16plus", source="github", pretrained=False).cuda().eval()
        with torch.no_grad():
            y = net.get_intermediate_layers(torch.randn(1, 3, 512, 512, device="cuda"), n=1, reshape=True, norm=True)[-1]
        out["dinov3_backbone_random_weights"] = {"output_shape": list(y.shape),
                                                 "parameters_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 1)}
        out["max_memory_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if os.environ.get("TORCH_VRAM_STATS_JSON"):
            with open(os.environ["TORCH_VRAM_STATS_JSON"], "w") as f:
                json.dump({"max_memory_allocated_mib": out["max_memory_allocated_mib"]}, f)
    except Exception:
        errors.append(traceback.format_exc())
    out["errors"], out["ready"] = errors, not errors
    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0 if out["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
