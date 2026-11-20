#!/usr/bin/env python3
"""Digitise acetone site-site g(r) from McLain, Soper & Luzar, J. Chem. Phys. 124, 074502 (2006), Fig. 2
(EPSR fits to neutron diffraction of h6/d6/0.5:0.5 acetone, 298 K; solid line = FHMK reference potential).

Source: data/expt_rdf/source/mclain2006_fig2_screenshot.png (screenshot of the publisher PDF, 719 x 796 px,
provided by the author 20 Nov 2026). These are EPSR model curves fitted to F(Q), not a direct measurement.

Calibration per panel from the axis lines: x-axis row = g 0, top of the y-axis line = g 2, y-axis column = r 0,
right end of the x-axis line = r 16 A (ticks 0..16). The curve is traced column by column as the centroid of the
dark pixels, skipping the axis line and the panel title box. Resolution ~0.086 A/px in r and ~0.02/px in g;
quoted uncertainty 1 px of the thick stroke: +-0.1 A in r, +-0.03 in g.
usage: python3 scripts/digitise_mclain2006_fig2.py   (writes data/expt_rdf/aco_cc.csv, aco_oh.csv, aco_oo.csv)
"""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/expt_rdf/source/mclain2006_fig2_screenshot.png'
OUT = ROOT / 'data/expt_rdf'
DARK, AXIS = 120, 215          # grey levels: curve stroke / (lighter) axis lines

# panel boxes (x0, y0, x1, y1) in source pixels, and title boxes to skip, in (r, g) units: r > rmin and g > gmin
PANELS = {
    'aco_cc': dict(box=(240, 355, 470, 470), skip=(9.0, 1.25), pair='C(O)-C(O)', name='g_CcCc'),
    # g_HO: faint grey axes are not detected; calibration read off the enlarged panel (axis rows/columns of the
    # neighbouring panels in the same row/column: r0 31, r16 216, g0 331; g2 = g0 - 2*(g0 - g1), g1 row 281)
    'aco_oh': dict(box=(10, 225, 235, 340), skip=(9.0, 1.25), pair='O-H(methyl)', name='g_HO',
                   cal=dict(px_r0=31, px_r16=216, px_g0=331, px_g2=231)),
    'aco_oo': dict(box=(240, 485, 470, 600), skip=(9.0, 1.45), pair='O-O', name='g_OO'),
}


def calibrate(g, box):
    x0b, y0b, x1b, y1b = box
    sub = g[y0b:y1b, x0b:x1b] < AXIS
    # x-axis: the row with the longest dark run in the lower half
    best = (0, 0, 0, 0)
    for y in range(sub.shape[0] // 2, sub.shape[0]):
        r = sub[y]; cur = 0
        for x in range(r.size):
            cur = cur + 1 if r[x] else 0
            if cur > best[0]: best = (cur, y, x - cur + 1, x)
    _, ya, xa0, xa1 = best
    # y-axis: the column near the left end of the x-axis with the longest vertical run ending at the x-axis
    bestc = (0, 0, 0)
    for x in range(max(0, xa0 - 3), xa0 + 4):
        c = sub[:ya + 1, x]; n = 0
        for y in range(ya, -1, -1):
            if c[y]: n += 1
            elif n > 3 and not c[max(0, y - 1)]: break
        if n > bestc[0]: bestc = (n, x, ya - n + 1)
    _, xb, ytop = bestc
    return dict(px_r0=xb + x0b, px_r16=xa1 + x0b, px_g0=ya + y0b, px_g2=ytop + y0b)


def trace(g, box, cal, skip):
    x0b, y0b, x1b, y1b = box
    r_of = lambda px: 16.0 * (px - cal['px_r0']) / (cal['px_r16'] - cal['px_r0'])
    g_of = lambda py: 2.0 * (cal['px_g0'] - py) / (cal['px_g0'] - cal['px_g2'])
    rs, gs = [], []
    for px in range(cal['px_r0'] + 2, cal['px_r16'] + 1):
        col = g[cal['px_g2']:cal['px_g0'] + 2, px] < DARK
        ys = np.nonzero(col)[0] + cal['px_g2']
        ys = ys[np.abs(ys - cal['px_g0']) > 1]                     # drop the axis line
        r = r_of(px)
        ys = ys[~((r > skip[0]) & (g_of(ys) > skip[1]))]           # drop the title box
        if ys.size == 0:
            if r < 3.5: rs.append(r); gs.append(0.0)               # curve lies on the axis (g = 0)
            continue
        # largest connected run of dark pixels = the stroke
        runs = np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1)
        run = max(runs, key=len)
        rs.append(r); gs.append(g_of(run.mean()))
    return np.array(rs), np.array(gs)


def main():
    g = np.array(Image.open(SRC).convert('L')).astype(int)
    for key, p in PANELS.items():
        cal = p.get('cal') or calibrate(g, p['box'])
        r, gr = trace(g, p['box'], cal, p['skip'])
        i = int(np.argmax(np.where(r < 8, gr, -1)))
        head = (f"# McLain, Soper, Luzar, J. Chem. Phys. 124, 074502 (2006), Fig. 2, {p['name']} (acetone {p['pair']}), "
                f"EPSR fit to neutron diffraction, FHMK reference potential, 298 K; NOT a direct measurement\n"
                f"# digitised by scripts/digitise_mclain2006_fig2.py from {SRC.name}; calibration px {cal}; "
                f"uncertainty +-0.1 A in r, +-0.03 in g\n# first max {r[i]:.2f} A, {gr[i]:.2f}\n# label: EPSR fit to neutron data (McLain 2006)\nr_A,g")
        np.savetxt(OUT / f'{key}.csv', np.c_[r, gr], delimiter=',', fmt='%.4f', header=head, comments='')
        print(f'{key}: {len(r)} pts, cal {cal}, first max {r[i]:.2f} A / {gr[i]:.2f}, tail mean (r>12) {gr[r > 12].mean():.3f}')


if __name__ == '__main__':
    main()
