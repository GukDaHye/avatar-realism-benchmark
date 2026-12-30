#!/usr/bin/env python3
"""montage.py out.png cols cellwidth img...   pictures side by side with their names (development look)."""
import os
import sys

from PIL import Image, ImageDraw

out, cols, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ims = [Image.open(p).convert("RGB") for p in sys.argv[4:]]
ims = [i.resize((w, round(i.height * w / i.width)), Image.LANCZOS) for i in ims]
h = max(i.height for i in ims)
S = Image.new("RGB", (cols * w, -(-len(ims) // cols) * h), (30, 30, 30))
d = ImageDraw.Draw(S)
for k, (i, p) in enumerate(zip(ims, sys.argv[4:])):
    S.paste(i, (k % cols * w, k // cols * h))
    d.text((k % cols * w + 6, k // cols * h + 6), os.path.basename(p)[:-4], fill=(255, 255, 0))
S.save(out)
