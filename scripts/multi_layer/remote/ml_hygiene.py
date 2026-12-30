"""Isolation, temp inputs and licence audit. No bpy needed."""
import email.parser
import fnmatch
import hashlib
import json
import os
import re

import ml_guard

GB = ml_guard.GB
# Names a package has on disk or at import time when they differ from the name in the contract.
ALIASES = {"libigl": {"igl", "pyigl"}, "sentfromspacevr/robust-weight-transfer": {"sentfromspacevr"}, "briaai/RMBG-2.0": {"rmbg", "briarmbg"}, "MoGe-2": {"moge"},
           "Hunyuan3D": {"hy3dgen"}}
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
GPL = re.compile(r"\b[AL]?GPL|General Public Licen[sc]e", re.I)


def isolation(foreign, home="/home/higgs", own="multi-layer-bench", baseline=f"{GB}/outputs/preflight_baseline.json", tmp_roots=("/tmp", "/var/tmp"),
              allowed=("gpu_multilayer.lock",)):
    """New home entries, changed dotfiles and own files in the system temp folders since the baseline. foreign: contract patterns."""
    skip = lambda n: any(fnmatch.fnmatch(n, f) for f in foreign)
    res = {"baseline_found": os.path.isfile(baseline), "ignored_foreign_patterns": list(foreign)}
    if not res["baseline_found"]:
        return False, res
    with open(baseline) as f:
        base = json.load(f)
    now = []
    for d, ds, fs in os.walk(home):
        if d == home:
            ds[:] = [x for x in ds if x != own and not skip(x)]
            fs = [x for x in fs if not skip(x)]
        now += [os.path.relpath(os.path.join(d, x), home) for x in ds + fs]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
    res["new_home_entries"] = sorted(set(now) - set(base["home_tree"]))
    res["changed_dotfiles"] = [f for f, h in base["sha256"].items() if sha(os.path.join(home, f)) != h]
    known, stray = {*base["own_files_in_tmp"], *base["own_files_in_var_tmp"], *allowed}, []
    for r in tmp_roots:
        for x in sorted(os.listdir(r)) if os.path.isdir(r) else []:
            try:
                if x not in known and not skip(x) and os.lstat(os.path.join(r, x)).st_uid == os.getuid():
                    stray.append(os.path.join(r, x))
            except FileNotFoundError:  # a live foreign job may delete its files while we look
                pass
    res["own_files_in_system_temp"] = stray
    return not any(res[k] for k in ("new_home_entries", "changed_dotfiles", "own_files_in_system_temp")), res


def banned_matcher(policy):
    tokens = {b: norm(b.split("/")[-1]) for b in policy["banned_packages_and_weights"]}
    alias = {b: ALIASES.get(b, set()) for b in tokens}

    def hit(name):
        parts = {norm(p) for p in re.split(r"[./\\]|--|-\d", name)}
        return [b for b, k in tokens.items() if k in norm(name) or alias[b] & parts or any(len(a) > 8 and a in norm(name) for a in alias[b])]
    return hit


def python_licences(root):
    """Short licence fields of every installed distribution, per environment."""
    out = []
    for d, ds, _ in os.walk(root):
        ds[:] = [x for x in ds if x != "__pycache__"]
        if not d.endswith(".dist-info"):
            continue
        try:
            with open(os.path.join(d, "METADATA"), encoding="utf-8", errors="replace") as f:
                m = email.parser.HeaderParser().parse(f)
        except OSError:
            continue
        short = [x for x in (m.get("License-Expression"), m.get("License")) if x and len(x) < 200]
        out.append({"env": os.path.relpath(d, root).split(os.sep)[0], "name": m.get("Name"), "version": m.get("Version"),
                    "license": "; ".join(short + [c.split("::")[-1].strip() for c in m.get_all("Classifier", []) if c.startswith("License")])})
        ds[:] = []
    return out


def node_licences(folders):
    out = []
    for root in folders:
        for d, ds, fs in os.walk(root):
            up = os.path.dirname(d)
            if os.path.basename(up).startswith("@"):
                up = os.path.dirname(up)
            if "package.json" in fs and os.path.basename(up) == "node_modules":
                with open(os.path.join(d, "package.json")) as f:
                    p = json.load(f)
                if p.get("name") and p.get("version"):
                    out.append({"name": p["name"], "version": p["version"], "license": p.get("license")})
    return out


def license_audit(policy, licenses=(), loaded_modules=(), root=GB, verification_envs=("render",), tags=None):
    """Banned names in installed trees, weights, declarations and loaded modules, plus GPL metadata outside the verification env.

    licenses: declared entries {name, license, role}. loaded_modules: sys.modules names of the processes that really ran.
    """
    hit, found = banned_matcher(policy), []
    trees = [os.path.join(root, "envs")] + [os.path.join(root, "tools", x) for x in ("draco", "web-build")]
    scanned = 0
    for r in trees:
        for d, ds, fs in os.walk(r):
            scanned += len(ds) + len(fs)
            found += [{"banned": b, "where": os.path.join(d, x)} for x in ds + fs for b in hit(x)]
            ds[:] = [x for x in ds if not hit(x) and x != "__pycache__"]
    hub = os.path.join(root, "cache", "hf", "hub")
    found += [{"banned": b, "where": os.path.join(hub, x)} for x in (os.listdir(hub) if os.path.isdir(hub) else []) for b in hit(x)]
    found += [{"banned": b, "where": f"loaded module {x}"} for x in loaded_modules for b in hit(x)]
    entries = tags(list(licenses)) if tags else [dict(e, flags=[]) for e in licenses]
    found += [{"banned": b, "where": f"declared: {e.get('name')}"} for e in entries for b in hit(str(e.get("name", "")))]
    flags = sorted({f for e in entries for f in e["flags"]})
    other = [f"{e['name']}: {e.get('license')}" for e in entries if e.get("license") not in policy["allowed_runtime_licenses"] and e.get("role") != "verification_only"]
    py = python_licences(os.path.join(root, "envs"))
    gpl = [p for p in py if GPL.search(p["license"])]
    node = node_licences(trees[1:])
    node_other = [f"{p['name']}: {p['license']}" for p in node if p["license"] not in policy["allowed_runtime_licenses"]]
    runtime_gpl = [p for p in gpl if p["env"] not in verification_envs]
    return not (found or flags or other or runtime_gpl or node_other), {
        "banned_found": found[:50], "license_flags": flags, "runtime_licenses_not_on_allow_list": other, "gpl_metadata_in_runtime_envs": runtime_gpl,
        "node_licenses_not_on_allow_list": node_other, "gpl_metadata_in_verification_envs": [f"{p['name']} {p['version']}: {p['license']}" for p in gpl if p["env"] in verification_envs],
        "installed_entries_scanned": scanned, "python_distributions": len(py), "node_packages": len(node), "loaded_modules_scanned": len(loaded_modules), "licenses": entries,
        "licenses_declared": bool(entries)}
