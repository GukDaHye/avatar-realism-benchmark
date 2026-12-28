#!/usr/bin/env python3
"""Check access to the gated SAM 3D Body checkpoints (Hard Blocker #1). Stdlib only, no download.

Asks for the first bytes of every file inference needs: the repo page and /api/models answer 200 even
when the files are gated. Exit code 0: a repo is accessible, 3: gated (401/403), 4: other failure.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

REPOS = ["facebook/sam-3d-body-dinov3", "facebook/sam-3d-body-vith"]  # order of preference
FILES = ["model_config.yaml", "model.ckpt", "assets/mhr_model.pt"]


def read_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for home in (os.environ.get("HF_HOME"), os.path.expanduser("~/.cache/huggingface")):
        path = os.path.join(home or "", "token")
        if home and os.path.isfile(path):
            with open(path) as f:
                return f.read().strip()
    return None


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """The file host is signed by URL; the token must not be forwarded to it."""

    def redirect_request(self, req, *args):
        new = super().redirect_request(req, *args)
        if new is not None:
            new.headers.pop("Authorization", None)
        return new


def request(url, token, byte_range=None):
    headers = {"User-Agent": "python-urllib"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if byte_range:
        headers["Range"] = f"bytes={byte_range}"
    try:
        opener = urllib.request.build_opener(NoAuthRedirect)
        with opener.open(urllib.request.Request(url, headers=headers), timeout=30) as r:
            return r.status, r.read(65536), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, b"", dict(e.headers)
    except (urllib.error.URLError, TimeoutError) as e:
        return None, str(e).encode(), {}


def classify(files):
    """HTTP code that stands for the repo: 200 only when every file can be read."""
    codes = [f["http_status"] for f in files.values()]
    if all(c in (200, 206) for c in codes):
        return 200
    return next((c for c in codes if c not in (200, 206)), None)


def check(repos=REPOS, get=request):
    token = read_token()
    status, body, _ = get("https://huggingface.co/api/whoami-v2", token) if token else (None, b"", {})
    user = json.loads(body).get("name") if status == 200 else None
    out = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S%z"), "hf_username": user,
           "token_present": bool(token), "repos": {}, "selected_repo": None}
    for repo in repos:
        files = {}
        for name in FILES:
            code, _, headers = get(f"https://huggingface.co/{repo}/resolve/main/{name}", token, "0-15")
            files[name] = {"http_status": code, "error": headers.get("X-Error-Code")}
        out["repos"][repo] = {"url": f"https://huggingface.co/{repo}", "http_status": classify(files), "files": files}
        if out["repos"][repo]["http_status"] == 200 and not out["selected_repo"]:
            out["selected_repo"] = repo
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-json")
    a = ap.parse_args()
    out = check()
    print(json.dumps(out, indent=2))
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(out, f, indent=2)
    if out["selected_repo"]:
        return 0
    return 3 if all(r["http_status"] in (401, 403) for r in out["repos"].values()) else 4


if __name__ == "__main__":
    sys.exit(main())
