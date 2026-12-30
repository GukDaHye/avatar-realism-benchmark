#!/usr/bin/env python3
"""montage.py <out.png> <columns> <cell width> <images...>   quick labelled contact sheet for development"""
import os
import sys

from PIL import Image, ImageDraw
out, cols, w, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
ims = [Image.open(f).convert("RGB") for f in files]
h = max(round(i.height * w / i.width) for i in ims)
s = Image.new("RGB", (cols * w, -(-len(ims) // cols) * h))
for k, (i, f) in enumerate(zip(ims, files)):
    x, y = k % cols * w, k // cols * h
    s.paste(i.resize((w, round(i.height * w / i.width)), Image.LANCZOS), (x, y))
    ImageDraw.Draw(s).text((x + 4, y + 3), os.path.basename(f)[:-4], fill=(255, 40, 40))
s.save(out)
