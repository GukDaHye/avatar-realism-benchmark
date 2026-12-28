#!/usr/bin/env python3
"""SAM 3D Body inference with the official code (.venv-sam3d). Run every call under gpu_lock.sh + vram_monitor.py.

  --stage prepare   official person detector (ViTDet) and camera intrinsics -> <out>/prepare.json
  --stage infer     official SAM 3D Body -> MHR for the same image -> <out>/

Two processes, so that the detector weights are out of VRAM before the body model loads.
Camera: by default the official code's own fallback (focal length = image diagonal), the same for both photos. The
optional MoGe-2 estimator (--fov moge2) has CC BY-NC-SA 4.0 weights since 2026-12-11: non-commercial use only.
There is no fallback model: without the gated checkpoint this script fails.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VENDOR = os.path.join(ROOT, "vendor", "sam-3d-body")
sys.path.insert(0, VENDOR)
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".cache", "torch"))


def write_vram_stats():
    path = os.environ.get("TORCH_VRAM_STATS_JSON")
    if path:
        with open(path, "w") as f:
            json.dump({"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                       "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1)}, f)


def prepare(a):
    from tools.build_detector import HumanDetector
    img = cv2.imread(a.image)
    h, w = img.shape[:2]
    t0 = time.time()
    det = HumanDetector(name="vitdet", device="cuda", path=a.detector_dir or "")
    boxes = det.run_human_detection(img, det_cat_id=0, bbox_thr=0.8, nms_thr=0.3, default_to_full_image=False)
    if not len(boxes):
        raise SystemExit(f"no person found in {a.image}")
    box = max(boxes.tolist(), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    del det
    torch.cuda.empty_cache()
    if a.fov == "moge2":
        from tools.build_fov_estimator import FOVEstimator
        est = FOVEstimator(name="moge2", device="cuda", path="microsoft/moge-2-vitl-normal")
        k = est.get_cam_intrinsics(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))[0].tolist()
    else:
        d = float(np.hypot(h, w))  # as in sam_3d_body/data/utils/prepare_batch.py
        k = [[d, 0.0, w / 2], [0.0, d, h / 2], [0.0, 0.0, 1.0]]
    out = {"image": os.path.relpath(os.path.abspath(a.image), ROOT), "image_size": [w, h], "person_count": len(boxes),
           "bbox_xyxy": box, "cam_int": k, "fov_source": a.fov, "vertical_fov_deg": float(np.degrees(2 * np.arctan(h / 2 / k[1][1]))),
           "wall_time_sec": round(time.time() - t0, 3)}
    with open(os.path.join(a.out, "prepare.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out))


def infer(a):
    from huggingface_hub import snapshot_download
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    with open(os.path.join(a.out, "prepare.json")) as f:
        prep = json.load(f)
    t0 = time.time()
    snap = snapshot_download(a.repo)
    mhr_path = os.path.join(snap, "assets", "mhr_model.pt")
    model, cfg = load_sam_3d_body(os.path.join(snap, "model.ckpt"), device=torch.device("cuda"), mhr_path=mhr_path)
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    t1 = time.time()
    people = est.process_one_image(a.image, bboxes=np.array([prep["bbox_xyxy"]], np.float32),
                                   cam_int=torch.tensor([prep["cam_int"]], dtype=torch.float32))
    torch.cuda.synchronize()
    t2 = time.time()
    if len(people) != 1:
        raise SystemExit(f"expected one person, got {len(people)}")
    p = {k: np.asarray(v) for k, v in people[0].items() if v is not None}
    if not all(np.isfinite(v).all() for v in p.values()):
        raise SystemExit("non-finite values in the prediction")
    np.savez_compressed(os.path.join(a.out, "mhr_result.npz"), faces=est.faces, cam_int=np.array(prep["cam_int"]), **p)

    verts, f, t = p["pred_vertices"], float(np.ravel(p["focal_length"])[0]), np.ravel(p["pred_cam_t"])
    with open(os.path.join(a.out, "mhr_mesh_camera_space.obj"), "w") as o:
        o.write("# OpenCV camera space (y down, z forward), metres\n")
        o.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts + t)
        o.writelines(f"f {i} {j} {k}\n" for i, j, k in est.faces + 1)
    img = cv2.imread(a.image)
    k = np.array(prep["cam_int"])
    q = verts + t
    uv = np.stack([f * q[:, 0] / q[:, 2] + k[0, 2], f * q[:, 1] / q[:, 2] + k[1, 2]], 1)
    over = img.copy()
    tri = uv[est.faces]
    front = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) != 0
    cv2.fillPoly(over, [np.round(x).astype(np.int32) for x in tri[front]], (230, 150, 60))
    cv2.imwrite(os.path.join(a.out, "overlay.png"), cv2.addWeighted(img, 0.5, over, 0.5, 0))
    info = {"model": a.repo, "checkpoint_revision": os.path.basename(snap), "mhr_model_path": mhr_path,
            "image": prep["image"], "inference_type": "full (body + hand decoders)",
            "model_load_sec": round(t1 - t0, 3), "inference_time_sec": round(t2 - t1, 3),
            "focal_length_px": f, "camera_translation_m": t.tolist(),
            "camera_extrinsics": np.block([[np.eye(3), t.reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(),
            "vertices": len(verts), "faces": len(est.faces),
            **{n: np.ravel(p[n]).tolist() for n in ("shape_params", "scale_params", "global_rot", "body_pose_params",
                                                    "hand_pose_params", "mhr_model_params")}}
    with open(os.path.join(a.out, "inference.json"), "w") as o:
        json.dump(info, o, indent=2)
    print(f"[sam3d] {a.image}: load {t1 - t0:.1f}s infer {t2 - t1:.2f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prepare", "infer"], required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", help="Hugging Face repo chosen by check_hf_access.py")
    ap.add_argument("--detector-dir", help="folder with model_final_f05665.pkl")
    ap.add_argument("--fov", choices=["default", "moge2"], default="default")
    a = ap.parse_args()
    if a.stage == "infer" and not a.repo:
        ap.error("--repo is required for --stage infer")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    os.makedirs(a.out, exist_ok=True)
    a.image, a.out = os.path.abspath(a.image), os.path.abspath(a.out)
    try:
        (prepare if a.stage == "prepare" else infer)(a)
    finally:
        write_vram_stats()


if __name__ == "__main__":
    main()
