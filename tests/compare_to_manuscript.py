#!/usr/bin/env python
"""Pixel comparison of the redrawn v1 figures (out/*.pdf) with the manuscript's figures/{main,si}/*.pdf (needs Ghostscript and a checkout
of the manuscript).  Every page of both PDFs is rasterised at 100 dpi (grey scale); a pixel differs if the grey values differ by more than 16/255.
Exit status 1 if a listed figure is missing on either side, has another page count or size, or differs in more than 0.1 % of its pixels.
Usage: python tests/compare_to_manuscript.py <manuscript_dir>   (the directory that holds figures/main and figures/si)"""
import glob, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image
# (file written to out/, file name in the manuscript); every figure included by v1_body.tex and si_body_v1.tex
V1 = [(n, n) for n in """fig01_pbc_validation_v1 fig02_data_v1 fig03_holes_v1 fig05_dcm_v1 fig06_acetone_v1 fig09_dcmnet fig07_ir_v1 fig10_limits_v1
figD1_eint_parity_v1 figD2_force_parity_v1 figD3_rotation_maps_v1 figS_structure_v1 figD6_msd_v1 figD7_fq_v1 figS_embedded_shell_v1
figD8_ir_full_v1 figD9_ir_budget_v1 figS_ncut_1d_v1 figS_ncut_bands_v1 figS_dmc_convergence_v1 figS_threebody_v1""".split()]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")

def raster(pdf, tmp):
    pre = os.path.join(tmp, "p"); [os.remove(f) for f in glob.glob(pre + "*.png")]
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r100", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={pre}%03d.png", pdf], check=True)
    return [np.asarray(Image.open(f).convert("L"), float) for f in sorted(glob.glob(pre + "*.png"))]

def main():
    M = sys.argv[1]; tmp = tempfile.mkdtemp(); bad = 0
    for mine, theirs in V1:
        f = os.path.join(OUT, mine + ".pdf"); ref = glob.glob(os.path.join(M, "figures", "*", theirs + ".pdf"))
        if not ref or not os.path.isfile(f): print(f"{mine:34s} MISSING ({'manuscript' if not ref else 'out/'})"); bad += 1; continue
        a, b = raster(f, tmp), raster(ref[0], tmp)
        if len(a) != len(b) or any(x.shape != y.shape for x, y in zip(a, b)): print(f"{mine:34s} DIFFERENT SIZE OR PAGE COUNT"); bad += 1; continue
        d = max((np.abs(x - y) > 16).mean() for x, y in zip(a, b))
        print(f"{mine:34s} differing pixels {100*d:.3f}%"); bad += d > 0.001
    print("figures differing or missing:", bad); return int(bad > 0)

if __name__ == "__main__":
    sys.exit(main())
