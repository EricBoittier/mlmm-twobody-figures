#!/usr/bin/env python3
"""Reproducible digitisation of the RMC/NX (dashed) partial g(r) of liquid CH2Cl2 from
Pothoczki, Kohara, Pusztai, J. Mol. Liq. 153, 112-116 (2010), doi:10.1016/j.molliq.2010.01.011, Fig. 4.
Caption (publisher page): "Partial radial distribution functions for CH2Cl2. (a) C-C; (b) H-H; (c) C-H; (d) H-Cl;
(e) C-Cl; and (f) Cl-Cl. Solid line: HS; dashed line: RMC/NX."  -> we want the DASHED stroke.

Source image: data/expt_rdf/source/pothoczki2010_fig4_gr4.jpg (378x473 px, 8-bit grey), downloaded 20 Nov 2026 from
https://ars.els-cdn.com/content/image/1-s2.0-S0167732210000346-gr4.jpg (sha256 checked below).

Method (per panel a, d, f):
 1. Axis calibration on tick marks: x major ticks (outward, the 2 rows under the x-axis line) and y major ticks
    (outward, the 2 columns left of the y-axis line) are located as darkness-weighted centroids in a +-3 px window
    around their nominal position; r(col) and g(row) are least-squares lines through them. Fit residuals are reported.
 2. Ink mask: grey < INK. Each pixel column inside the plot area is split into runs of ink rows.
 3. The solid (HS) stroke is continuous, the dashed (RMC/NX) one is broken. A dynamic programme picks one run per column
    that minimises the summed vertical jump: that path is the solid stroke.
 4. Any other run in that column (not touching the solid run) is the dashed stroke -> 'sep' point (row = run centre).
    If a column holds several such runs, the dashed stroke folds back inside that column (sharp peak or dip, pieces split by
    a dash gap): the piece farthest from the solid stroke is taken and its outer edge is used (tip rule; sets e.g. the C-C
    maximum, 1.67 instead of 1.57 from the run centre).
    A column with only the solid run is either a dash gap or a place where both strokes overlap. It is accepted as a
    'merged' point if it lies in a stretch of >= LONG consecutive single-run columns (dash gaps are shorter, so there the
    strokes coincide), or if its centre is within MERGE_TOL px of the line through the nearest 'sep' points on both sides
    (within MAX_GAP columns); otherwise the column is left out (no interpolated points are written).
 5. Columns before r_min (intramolecular spike) are skipped; the panel letter box is masked.
Output: data/expt_rdf/dcm_{cc,hcl,clcl}.csv (format of data/expt_rdf/README.md) + source/pothoczki2010_fig4_digitisation.json
 (calibration, residuals, per-point flags) + source/pothoczki2010_fig4_overlay.png (traced points on the image, for checking).
Run: python3 scripts/digitise_pothoczki2010_fig4.py
"""
import hashlib, json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'data/expt_rdf/source/pothoczki2010_fig4_gr4.jpg')
SHA = '3327a2e81c6c6fc1e1933d596fbff2e61b0450ac143acfdcb98f8b2f0282657b'
URL = 'https://ars.els-cdn.com/content/image/1-s2.0-S0167732210000346-gr4.jpg'
OUT = os.path.join(ROOT, 'data/expt_rdf/')
INK, MERGE_TOL, MAX_GAP, LONG = 145, 2.5, 12, 8

# per panel: x-axis row, y-axis column, nominal x ticks {r: col}, nominal y ticks {g: row}, r range, letter mask (r0,r1,c0,c1)
PANELS = {
 'cc':   dict(sub='a', pair='C-C',   xrow=155, ycol=40,  xt={2:52, 4:75, 6:99, 8:122, 10:146, 12:169},
              yt={0.0:155, 0.5:116, 1.0:78, 1.5:40}, rmin=3.0, rmax=12.95, gmax=1.75, mask=(20, 50, 100, 150)),
 'hcl':  dict(sub='d', pair='H-Cl',  xrow=296, ycol=234, xt={2:254, 4:294, 6:334, 8:375},
              yt={0.0:296, 0.5:257, 1.0:219, 1.5:181}, rmin=2.58, rmax=7.95, gmax=1.62, mask=(178, 199, 305, 332)),
 'clcl': dict(sub='f', pair='Cl-Cl', xrow=436, ycol=234, xt={2:254, 4:294, 6:334, 8:375},
              yt={0.0:436, 0.5:403, 1.0:370, 1.5:337}, rmin=3.22, rmax=7.95, gmax=1.70, mask=(318, 338, 302, 320)),
}


def centroid(profile, lo):
    w = np.clip(profile - profile.min(), 0, None)
    return lo + (w * np.arange(len(w))).sum() / w.sum()


def calibrate(a, P):
    dark = 255.0 - a
    xs, xr = [], []
    for r, c in P['xt'].items():
        lo = c - 3; prof = dark[P['xrow'] + 1:P['xrow'] + 3, lo:c + 4].sum(0)
        xs.append(centroid(prof, lo)); xr.append(r)
    ys, yg = [], []
    for g, rw in P['yt'].items():
        if abs(rw - P['xrow']) < 1:          # g=0 tick coincides with the x-axis line: use the axis-line centroid
            prof = dark[rw - 3:rw + 4, P['ycol'] + 5:P['ycol'] + 60].sum(1); ys.append(centroid(prof, rw - 3))
        else:
            prof = dark[rw - 3:rw + 4, P['ycol'] - 3:P['ycol'] - 1].sum(1); ys.append(centroid(prof, rw - 3))
        yg.append(g)
    mx = np.polyfit(xs, xr, 1); my = np.polyfit(ys, yg, 1)
    resx = np.array(xr) - np.polyval(mx, xs); resy = np.array(yg) - np.polyval(my, ys)
    return mx, my, dict(x_tick_px=[round(v, 2) for v in xs], x_tick_r=xr, y_tick_px=[round(v, 2) for v in ys], y_tick_g=yg,
                        dr_per_px=float(mx[0]), dg_per_px=float(my[0]),
                        x_fit_rms_A=float(np.sqrt((resx ** 2).mean())), y_fit_rms_g=float(np.sqrt((resy ** 2).mean())))


def runs(col):
    idx = np.where(col)[0]
    if len(idx) == 0: return []
    br = np.where(np.diff(idx) > 1)[0]
    st = np.r_[idx[0], idx[br + 1]]; en = np.r_[idx[br], idx[-1]]
    return list(zip(st, en))


def trace(a, P, mx, my):
    c_lo = int(np.ceil((P['rmin'] - mx[1]) / mx[0])); c_hi = int(np.floor((P['rmax'] - mx[1]) / mx[0]))
    top = int(np.floor((P['gmax'] - my[1]) / my[0]))
    ink = a < INK
    m0, m1, n0, n1 = P['mask']; ink[m0:m1, n0:n1] = False
    ink[P['xrow'] - 1:, :] = False                       # x-axis line and below
    cols = list(range(c_lo, c_hi + 1))
    R = [runs(ink[max(top, 0):P['xrow'] - 1, c]) for c in cols]
    R = [[(s + max(top, 0), e + max(top, 0)) for s, e in rr] for rr in R]
    # dynamic programme for the continuous (solid, HS) stroke
    INF = 1e9; cost = []; back = []
    for i, rr in enumerate(R):
        if not rr: rr = [(-1, -1)]; R[i] = rr
        if i == 0: cost.append([0.0] * len(rr)); back.append([0] * len(rr)); continue
        cc, bb = [], []
        for s, e in rr:
            best, arg = INF, 0
            for j, (s0, e0) in enumerate(R[i - 1]):
                if s < 0 or s0 < 0: d = 30.0
                else: d = max(0, s - e0, s0 - e)          # interval distance; 0 if they touch/overlap
                if cost[-1][j] + d < best: best, arg = cost[-1][j] + d, j
            cc.append(best); bb.append(arg)
        cost.append(cc); back.append(bb)
    k = int(np.argmin(cost[-1])); solid = [None] * len(R)
    for i in range(len(R) - 1, -1, -1):
        solid[i] = k; k = back[i][k]
    pts = []
    for i, c in enumerate(cols):
        s0, e0 = R[i][solid[i]]
        others = [(s, e) for j, (s, e) in enumerate(R[i]) if j != solid[i] and s >= 0 and (s > e0 + 1 or e < s0 - 1)]
        if others:
            # one residual run: its centre. Several: the dashed stroke folds back within one column (sharp peak/dip, the
            # gap between the pieces is a dash gap), so take the extreme piece, i.e. the one farthest from the solid stroke
            if len(others) == 1: s, e = others[0]; y = (s + e) / 2.0
            else:
                s, e = max(others, key=lambda q: abs((q[0] + q[1]) / 2 - (s0 + e0) / 2))
                y = float(s) if s < s0 else float(e)      # outer edge of the extreme piece (tip)
            pts.append((c, y, 'sep'))
        elif s0 >= 0:
            pts.append((c, (s0 + e0) / 2.0, 'single'))
    # accept 'single' columns as merged only if consistent with the bracketing 'sep' points
    sep = [(c, y) for c, y, f in pts if f == 'sep']
    # length of each stretch of consecutive 'single' columns: dash gaps are short (< LONG px); in a stretch >= LONG px the
    # two strokes coincide, so the single run is the dashed stroke too ('merged')
    stretch = {}; i = 0
    while i < len(pts):
        j = i
        while j < len(pts) and pts[j][2] == 'single' and pts[j][0] - pts[i][0] == j - i: j += 1
        for q in range(i, j): stretch[pts[q][0]] = j - i
        i = max(j, i + 1)
    out = []
    for c, y, f in pts:
        if f == 'sep': out.append((c, y, 'sep')); continue
        if stretch.get(c, 0) >= LONG: out.append((c, y, 'merged')); continue
        L = [q for q in sep if q[0] < c and c - q[0] <= MAX_GAP]; Rr = [q for q in sep if q[0] > c and q[0] - c <= MAX_GAP]
        if L and Rr:
            (c1, y1), (c2, y2) = L[-1], Rr[0]
            yi = y1 + (y2 - y1) * (c - c1) / (c2 - c1)
            if abs(y - yi) <= MERGE_TOL: out.append((c, y, 'merged'))
    r = np.polyval(mx, [p[0] for p in out]); g = np.polyval(my, [p[1] for p in out])
    return r, np.clip(g, 0, None), [p[2] for p in out], [(p[0], p[1]) for p in out], cols, solid, R


def main():
    raw = open(SRC, 'rb').read(); sha = hashlib.sha256(raw).hexdigest()
    if sha != SHA: sys.exit(f'source image sha256 mismatch: {sha}')
    a = np.array(Image.open(SRC).convert('L')).astype(float)
    meta = dict(source_image=os.path.relpath(SRC, ROOT), url=URL, sha256=sha, ink_threshold=INK, merge_tol_px=MERGE_TOL, max_gap_px=MAX_GAP, long_stretch_px=LONG, panels={})
    ov = np.stack([a] * 3, -1).astype(np.uint8)
    for key, P in PANELS.items():
        mx, my, cal = calibrate(a, P)
        r, g, fl, px, cols, solid, R = trace(a, P, mx, my)
        for (c, y), f in zip(px, fl):
            ov[int(round(y)), c] = (230, 0, 0) if f == 'sep' else (0, 160, 0)
        for i, c in enumerate(cols):
            s, e = R[i][solid[i]]
            if s >= 0: ov[int(round((s + e) / 2)), c] = (0, 90, 255)
        # error estimate: tick-fit rms + half-pixel quantisation + stroke-centre uncertainty (half stroke width ~1 px)
        er = float(np.hypot(cal['x_fit_rms_A'], abs(cal['dr_per_px'])))
        eg = float(np.hypot(cal['y_fit_rms_g'], abs(cal['dg_per_px']) * 1.0))
        n_sep = fl.count('sep'); n_mrg = fl.count('merged')
        cal.update(n_points=len(r), n_sep=n_sep, n_merged=n_mrg, err_r_A=round(er, 3), err_g=round(eg, 3),
                   merged_r=[round(float(x), 3) for x, f in zip(r, fl) if f == 'merged'])
        i = int(np.argmax(g)); cal['first_max'] = (round(float(r[i]), 3), round(float(g[i]), 3))
        meta['panels'][key] = cal
        hdr = [f"# source: Pothoczki, Kohara, Pusztai, J. Mol. Liq. 153, 112-116 (2010), Fig. 4({P['sub']}), CH2Cl2 {P['pair']} partial g(r), dashed curve = RMC/NX (caption: 'Solid line: HS; dashed line: RMC/NX')",
               "# doi: 10.1016/j.molliq.2010.01.011",
               f"# method: RMC/NX model (reverse Monte Carlo fitted jointly to neutron + X-ray structure factors) - model-derived partial, not a direct measurement. Digitised 20 Nov 2026 by scripts/digitise_pothoczki2010_fig4.py from the publisher JPEG ({URL}, 378x473 px, sha256 {sha[:12]}...): axes calibrated on {len(P['xt'])} x and {len(P['yt'])} y major ticks; dashed stroke separated from the continuous HS stroke column by column; no smoothing, no interpolated points. Points where the two strokes overlap are kept ('merged', {n_mrg} of {len(r)}: single-run stretches >= {LONG} px, or within {MERGE_TOL} px of the line between resolved dashed points); where the dashed stroke folds back within one pixel column the outer edge of the farthest piece is taken (peak tips). Intramolecular spike (r < {P['rmin']} A) omitted.",
               f"# uncertainty: 1 px = {abs(cal['dr_per_px']):.3f} A in r, {abs(cal['dg_per_px']):.4f} in g; tick-fit rms {cal['x_fit_rms_A']:.3f} A / {cal['y_fit_rms_g']:.4f}; estimated per-point error ~{er:.2f} A in r and ~{eg:.2f} in g for resolved ('sep') points, up to ~{eg*MERGE_TOL:.2f} in g for 'merged' points; larger (~0.05-0.1 in g) on steep edges. RMC statistical noise not included.",
               "# label: RMC fit to neutron+X-ray F(Q), Pothoczki 2010",
               "r_A,g"]
        with open(OUT + f'dcm_{key}.csv', 'w') as fh:
            fh.write('\n'.join(hdr) + '\n')
            for x, y in zip(r, g): fh.write(f'{x:.3f},{y:.3f}\n')
        print(key, {k: cal[k] for k in ('n_points', 'n_sep', 'n_merged', 'dr_per_px', 'dg_per_px', 'x_fit_rms_A', 'y_fit_rms_g', 'err_r_A', 'err_g', 'first_max')})
    json.dump(meta, open(OUT + 'source/pothoczki2010_fig4_digitisation.json', 'w'), indent=1)
    Image.fromarray(ov).resize((378 * 3, 473 * 3), Image.NEAREST).save(OUT + 'source/pothoczki2010_fig4_overlay.png')


if __name__ == '__main__':
    main()
