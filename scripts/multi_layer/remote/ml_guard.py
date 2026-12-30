"""Import first in every remote script: stops when the environment would write outside the workspace."""
import os
import sys

GB = "/home/higgs/multi-layer-bench"
FOREIGN_ROOTS = ("hair-bench", "garment-tee-bench", "turntable-vton")

if not os.path.realpath(os.environ.get("HOME", "/")).startswith(GB + "/"):
    sys.exit(f"refusing to run: HOME={os.environ.get('HOME')} is outside {GB}. Load it first: set -a; . {GB}/.env; set +a")
_bad = [k for k, v in os.environ.items() if any(f"/home/higgs/{r}" in v for r in FOREIGN_ROOTS)]
if _bad:
    sys.exit(f"refusing to run: these variables point into another project: {_bad}")
