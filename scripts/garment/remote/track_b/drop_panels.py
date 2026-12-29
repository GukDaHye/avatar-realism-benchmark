#!/usr/bin/env python3
"""Post-edit of a predicted pattern: remove whole panel groups (the skirt the model hangs below a top) and their stitches. Nothing else is changed.

  drop_panels.py <out dir> <pattern dir> [<pattern dir> ...]   copies every edited specification into <out dir>, untouched ones are skipped
"""
import glob
import json
import os
import re
import sys

GROUP = {"skirt": r"(ins_)?skirt_", "waistband": r"wb_"}


def drop(spec, groups):
    """Edits the specification file in place and returns the names of the removed panels."""
    d = json.load(open(spec))
    p = d["pattern"]
    gone = [n for n in p["panels"] if any(re.match(GROUP[g], n) for g in groups)]
    p["panels"] = {n: v for n, v in p["panels"].items() if n not in gone}
    p["stitches"] = [s for s in p["stitches"] if not any(isinstance(e, dict) and e.get("panel") in gone for e in s)]
    if "panel_order" in p:
        p["panel_order"] = [n for n in p["panel_order"] if n not in gone]
    json.dump(d, open(spec, "w"))
    return gone


if __name__ == "__main__":
    out = sys.argv[1]
    for d in sys.argv[2:]:
        for f in sorted(glob.glob(f"{d}/*/*_specification.json")):
            n = os.path.basename(os.path.dirname(f))
            if n.startswith("skirt"):
                continue
            os.makedirs(f"{out}/{n}", exist_ok=True)
            t = f"{out}/{n}/{n}_specification.json"
            open(t, "w").write(open(f).read())
            gone = drop(t, ["skirt", "waistband"])
            if not gone:
                os.remove(t), os.rmdir(f"{out}/{n}")
                continue
            json.dump({"source": f, "removed_panels": gone}, open(f"{out}/{n}/post_edit.json", "w"))
