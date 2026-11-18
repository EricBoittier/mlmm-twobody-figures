#!/usr/bin/env python
"""Optional fidelity check (needs Ghostscript and a checkout of the manuscript repo): rasterise out/*.pdf and the manuscript's
figures/{main,si}/*.pdf at 80 dpi and report the fraction of pixels that differ.
NOTE (palette pass, 18 Nov 2026): the manuscript PDFs were regenerated with the autumn-caramel palette (figstyle.ROLE) at the same time as out/, so this check now compares the NEW renders (expected 0 differing figures); the pre-palette references are no longer in the repository.  Usage: python tests/compare_to_manuscript.py <manuscript_repo>"""
import glob, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image
M = sys.argv[1]; tmp = tempfile.mkdtemp(); bad = 0
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "out", "fig*.pdf"))):
    n = os.path.basename(f); ref = glob.glob(os.path.join(M, "figures", "*", n))
    if not ref: print(n, "not in manuscript"); continue
    im = []
    for p in (f, ref[0]):
        o = os.path.join(tmp, f"{len(im)}.png"); subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r80", "-dFirstPage=1", "-dLastPage=1", f"-sOutputFile={o}", p], check=True)
        im.append(np.asarray(Image.open(o).convert("L"), float))
    d = (np.abs(im[0] - im[1]) > 16).mean() if im[0].shape == im[1].shape else 1.0
    print(f"{n:40s} differing pixels {100*d:.3f}%"); bad += d > 0.001
print("figures differing:", bad)
