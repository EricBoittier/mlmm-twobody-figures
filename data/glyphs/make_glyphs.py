#!/usr/bin/env python3
"""POV-Ray pictograms 'which atom pair is this RDF trace?'. Input: glyphs/<tag>_pairs.json only (stored coordinates, no cluster data).
Output: glyphs/<tag>_<pair>.png (transparent background, orthographic, no random jitter -> deterministic).
Style: C grey, Cl olive green (as Fig. 2), H white, O red (as the box snapshot in panel d); the two atoms of the pair are opaque, ringed in black and
joined by a black bar; all other atoms and bonds are ghosted.   Usage: [POVRAY=/path/to/povray] python make_glyphs.py [dcm|aco ...]"""
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
POV = os.environ.get("POVRAY") or shutil.which("povray") or "povray"
COL = {1: (1.0, 1.0, 1.0), 6: (0.56, 0.56, 0.56), 8: (0.94, 0.10, 0.10), 17: (0.53, 0.58, 0.377)}
RAD = {1: 0.30, 6: 0.55, 8: 0.50, 17: 0.80}      # drawn radii (A), ~0.5 covalent so the dimer stays open
W, H = 480, 300

def safe(k): return re.sub(r"[^A-Za-z0-9]+", "", k)

def scene(g, pair):
    Z = g["Z"]; X = np.array(g["xyz_view_A"]); a, b = g["pairs"][pair]["atoms"]
    rad = np.array([RAD[z] for z in Z])[:, None] * 1.12 + 0.25
    lo, hi = (X - rad).min(0), (X + rad).max(0); X = X - (lo + hi) / 2      # same window for every pair of one dimer
    half = (hi - lo) / 2
    ext = max(half[0], half[1] * W / H)
    s = []
    s.append("#version 3.6;\nglobal_settings {assumed_gamma 2.2}\nbackground {color rgbt <1,1,1,1>}")
    ang = 2 * np.degrees(np.arctan(2 * ext / (2 * 40.0)))   # this POV-Ray build needs an explicit angle with the ortho camera (see make_renders.py)
    s.append(f"camera {{orthographic direction 1.0*z angle {ang:.5f} location <0,0,40> look_at <0,0,0> right {2*ext:.4f}*x up {2*ext*H/W:.4f}*y}}")
    s.append("light_source {<-15,25,60> color rgb 1.0}\nlight_source {<20,-10,40> color rgb 0.35}")
    fin = "finish {ambient 0.45 diffuse 0.6 specular 0.3 roughness 0.02}"
    hl = {a, b}
    def atom(i, tr):
        c = COL[Z[i]]; r = RAD[Z[i]] * (1.12 if i in hl else 1.0)
        return f"sphere {{<{X[i,0]:.4f},{X[i,1]:.4f},{X[i,2]:.4f}>, {r:.3f} texture {{pigment {{color rgbt <{c[0]},{c[1]},{c[2]},{tr}>}} {fin}}}}}"
    for i in range(len(Z)):
        s.append(atom(i, 0.0 if i in hl else 0.8))
    for i, j in g["bonds"]:
        tr = 0.0 if (i in hl and j in hl) else 0.82
        s.append(f"cylinder {{<{X[i,0]:.4f},{X[i,1]:.4f},{X[i,2]:.4f}>, <{X[j,0]:.4f},{X[j,1]:.4f},{X[j,2]:.4f}>, 0.07 texture {{pigment {{color rgbt <0.25,0.25,0.25,{tr}>}} {fin}}}}}")
    for i in hl:   # black ring, facing the camera, drawn in front of the sphere centre plane
        r = RAD[Z[i]] * 1.12 + 0.12
        s.append(f"torus {{{r:.3f}, 0.085 rotate <90,0,0> translate <{X[i,0]:.4f},{X[i,1]:.4f},{X[i,2]+0.02:.4f}> texture {{pigment {{color rgb <0,0,0>}} finish {{ambient 1 diffuse 0}}}}}}")
    # black bar between the two ring edges (the pair distance), in front of everything
    pa, pb = X[a], X[b]; d = pb - pa; u = d / np.linalg.norm(d)
    ra = RAD[Z[a]] * 1.12 + 0.2; rb = RAD[Z[b]] * 1.12 + 0.2
    q1, q2 = pa + u * ra, pb - u * rb
    if np.linalg.norm(q2 - q1) > 0.1 and np.dot(q2 - q1, u) > 0:
        zf = max(pa[2], pb[2]) + 1.0
        s.append(f"cylinder {{<{q1[0]:.4f},{q1[1]:.4f},{zf:.3f}>, <{q2[0]:.4f},{q2[1]:.4f},{zf:.3f}>, 0.07 texture {{pigment {{color rgb <0,0,0>}} finish {{ambient 1 diffuse 0}}}}}}")
    return "\n".join(s)

def render(tag):
    g = json.loads((HERE / f"{tag}_pairs.json").read_text())
    for pair in g["pairs"]:
        out = HERE / f"{tag}_{safe(pair)}.png"
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "s.pov"; p.write_text(scene(g, pair))
            cmd = [POV, str(p), f"+O{out}", f"+W{W}", f"+H{H}", "+FN", "+UA", "-D", "+A0.05", "+Q9"]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=t)
        if not out.exists(): print(r.stderr[-1500:]); raise SystemExit("povray failed " + pair)
        print("OK", out.name)
    crop(tag, g)

def crop(tag, g):
    """crop all pictograms of one dimer to the union of their opaque bounding boxes (identical window -> same geometry)"""
    from PIL import Image
    fs = [HERE / f"{tag}_{safe(k)}.png" for k in g["pairs"]]
    bb = None
    for f in fs:
        b = Image.open(f).getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
        bb = b if bb is None else (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    pad = 4; bb = (max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, W), min(bb[3] + pad, H))
    for f in fs: Image.open(f).crop(bb).save(f, optimize=True)

if __name__ == "__main__":
    for tag in (sys.argv[1:] or ["dcm", "aco"]): render(tag)
