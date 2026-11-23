"""Final Fig. 2 (PBC validation), Fig. 4 (acetone charges), Fig. 5 (IR).
Outputs (out/): fig01_pbc_validation.pdf (Fig. 2), fig09_dcmnet.pdf (Fig. 4), fig07_ir.pdf (Fig. 5).
Style: mmml 'nature' preset, Okabe-Ito semantic colours (ML/MM blue, CGenFF vermillion, reference black, hybrid/DCMnet green).
Run:  python scripts/make_figs_pbc_charges_ir.py [--only fig2,fig4,fig5]   (data: data/figdata/pbc_charges_ir, data/analysis/...)
Prints every annotated number."""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, csv, os, argparse
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import matplotlib.ticker
from matplotlib.patches import Circle, Rectangle, Wedge
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from figstyle import apply_plot_style, find_overlapping_text, ROLE, apply_palette, repeats_band, equil_span

ap = argparse.ArgumentParser()
ap.add_argument('--only', default='fig2,fig4,fig5', help='comma list of fig2,fig4,fig5 (fig2 also writes the NVE-drift panel: owned by another agent)')
args = ap.parse_args()
ROOT = str(REPO / 'scripts') + '/'
FD = DATA + 'figdata/pbc_charges_ir/'
OUT = OUTD
ESP = DATA + 'analysis/esp_polarization/data/'
DCMR = DATA + 'analysis/dcmnet_rescore/data/'
RENDER = DATA + 'renders/aco_dcmnet_sites.png'

apply_plot_style("nature")
apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 6.5, 'axes.titlesize': 8, 'lines.linewidth': 1.0, 'axes.unicode_minus': True,
                     'pdf.fonttype': 42})
ML, MM, REF, HY = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref'], ROLE['hybrid']   # method colours only
GR = '0.65'


def load(f):
    return list(csv.DictReader(l for l in open(FD + f) if not l.startswith('#')))


def col(rows, k, sel=None):
    return np.array([float(r[k]) if r[k] != '' else np.nan for r in rows if (sel is None or sel(r))])


def lab(ax, s, dx=0.0):
    ax.set_title(s, loc='left', fontsize=8, fontweight='bold', x=dx, pad=3)


def legend_below(ax, handles=None, labels=None, ncol=2, dy=-0.20, **kw):
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    return ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, dy), ncol=ncol, frameon=False,
                     handletextpad=0.5, columnspacing=1.2, borderaxespad=0, **kw)


def finish(fig, name, notes):
    fig.savefig(OUT + name + '.pdf')
    ov = find_overlapping_text(fig)
    print(f'[{name}] overlapping text pairs: {ov}')
    plt.close(fig)


def _ctext(ax, x, y, s, c, **kw):
    """Direct label in the colour of the series it names (review round 1: colour carries identity)."""
    kw.setdefault('fontsize', 7)
    return ax.text(x, y, s, color=c, **kw)


def _colour_legend_text(leg, colours):
    for t, c in zip(leg.get_texts(), colours):
        t.set_color(c)


def nve_replicas(mol):
    """64-bit NVE replicas (same protocol: equilibrated 32 A NVT frames f0..f3, 0.5 fs) of both engines from conservation_fp64_v2.
    Returns {engine: [(t_ps, [E-<E>]/N in 1e-3 kcal/mol), ...]}; JAX-MD (0.05 ps sampling) subsampled to the CHARMM 0.25 ps grid
    (instantaneous values, so the fluctuation amplitudes are comparable)."""
    import json
    W = DATA + 'analysis/conservation_fp64_v2/data/'
    inv = json.load(open(W + 'inventory.json')); out = {}
    for eng in ('CHARMM/MLpot', 'JAX-MD'):
        for r in inv:
            if not (r['id'].startswith('new_') and r['mol'] == mol and r['engine'] == eng):
                continue
            z = np.load(W + f"series/{r['id']}.npz"); t = z['t_ps']; e = z['E_kcal'] / r['N']
            if eng == 'JAX-MD':
                t, e = t[::5], e[::5]
            assert abs(np.median(np.diff(t)) - 0.25) < 1e-6, (r['id'], np.median(np.diff(t)))
            out.setdefault(eng, []).append((t, (e - e.mean()) * 1e3, r['id']))
    return out


# =====================================================================================================
# FIG. 2  PBC validation
# =====================================================================================================
def fig2():
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
    # 7.0 x 5.0 in: at \linewidth (6.5 in) and height <= 0.5\textheight (4.5 in) the figure prints at 0.90x, so 7 pt -> 6.3 pt
    fig = plt.figure(figsize=(7.0, 5.0))
    top = GridSpec(1, 1, figure=fig, left=0.005, right=0.995, top=0.962, bottom=0.6)[0]
    bot = GridSpec(1, 2, figure=fig, width_ratios=[2.4, 2.55], left=0.075, right=0.985, top=0.465, bottom=0.075, wspace=0.42)
    # ---------------- (a) neighbour-list pictograms, to scale (Angstrom), one window for all four: the +x face of the central cubic cell
    # (L = 32 A) at x = 32 with the periodic image region beyond it; same molecules in every scheme.
    #  a1 MLIP (PET/MACE): atom-centred r_c, ghost atoms, molecules cut.  a2 full CGenFF (CHARMM): atom pairs, LJ switched 10-12 A, PME, bonded exclusions.
    #  a3 ML/MM liquids (this work): whole-molecule pairs by centroid minimum image; ML < 4.5, switch 4.5-6.0, CGenFF tail to 10.5 (acetone) / 11 (DCM) A.
    #  a4 ML/MM/MM (Kow): solute ML; solute-solvent pairs as a3 (ML < 4.5, switch 4.5-6, switched CGenFF/TIP3P beyond); solvent-solvent classical.
    from matplotlib.colors import to_rgb
    L = 32.0
    R_ML, R_SW, R_ACO, R_DCM, R_C, LJ_ON, LJ_OFF = 4.5, 6.0, 10.5, 11.0, 6.0, 10.0, 12.0
    XW, YW = (16.5, 43.0), (3.0, 28.0)
    sa = GridSpecFromSubplotSpec(1, 4, subplot_spec=top, wspace=0.05)
    A = [fig.add_subplot(sa[k]) for k in range(4)]

    def mol_atoms(cen, ph):
        return [cen] + [cen + 1.9 * np.array([np.cos(ph + 2 * np.pi * k / 3), np.sin(ph + 2 * np.pi * k / 3)]) for k in range(3)]

    def glyph(ax, at, ec='k', fc='k', lw=0.5, z=4, ms=(3.6, 2.2)):
        for q in at[1:]:
            ax.plot([at[0][0], q[0]], [at[0][1], q[1]], '-', color=ec, lw=lw, zorder=z)
            ax.plot(*q, 'o', ms=ms[1], mfc=fc, mec=ec, mew=0.4, zorder=z)
        ax.plot(*at[0], 'o', ms=ms[0], mfc=fc, mec=ec, mew=0.5, zorder=z + 0.1)

    def glyph_wrapped(ax, at):
        """atom-wise wrapping (MLIP, CHARMM): atoms with x < L are real atoms of the cell, those beyond the face are ghosts."""
        for q in at[1:]:
            ax.plot([at[0][0], q[0]], [at[0][1], q[1]], '-', color='0.55', lw=0.5, zorder=4)
        for n_, q in enumerate(at):
            gh = q[0] >= L
            ax.plot(*q, 'o', ms=3.6 if n_ == 0 else 2.2, mfc='none' if gh else 'k', mec='0.55' if gh else 'k', mew=0.5, zorder=4.2)

    def frame(ax, title, tcol, rule, rcol):
        ax.set_aspect('equal'); ax.set_xlim(*XW); ax.set_ylim(*YW); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color('0.6'); s.set_linewidth(0.5)
        ax.axvspan(L, XW[1], color='0.94', lw=0, zorder=0)
        ax.axvline(L, color='k', lw=0.9, zorder=1)
        ax.text(L + 0.5, YW[1] - 0.6, 'image', fontsize=6.8, color='0.4', ha='left', va='top', zorder=7)
        ax.text(L - 0.5, YW[1] - 0.6, 'cell', fontsize=6.8, color='0.2', ha='right', va='top', zorder=7)
        ax.set_title(title, fontsize=7, pad=2, color=tcol)
        ax.text(0.0, -0.03, rule, transform=ax.transAxes, fontsize=6.8, color=rcol, ha='left', va='top', linespacing=1.0)

    def shell(ax, ci):   # switch shell as a caramel -> teal gradient (s_ML falls, s_MM rises)
        for r in np.linspace(R_ML, R_SW, 16)[:-1]:
            f = (r - R_ML) / (R_SW - R_ML); col_ = (1 - f) * np.array(to_rgb(ML)) + f * np.array(to_rgb(MM))
            ax.add_patch(Wedge(ci, r + (R_SW - R_ML) / 15, 0, 360, width=(R_SW - R_ML) / 15, fc=col_, alpha=0.35, ec='none', zorder=0.5))
        ax.add_patch(Circle(ci, R_ML, fc=ML, alpha=0.10, ec=ML, lw=0.8, ls='--', zorder=1))

    def ringlab(ax, ci, items):
        for r, c, s, ang in items:
            p = ci + r * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            ax.text(p[0], p[1], s, fontsize=6.8, color=c, ha='center', va='center', zorder=6, bbox=dict(fc='w', ec='none', pad=0.2, alpha=0.85))

    def pair_line(ax, ci, cj, kind):
        d = np.linalg.norm(cj - ci); dirn = (cj - ci) / d; nrm = np.array([-dirn[1], dirn[0]]) * 0.25
        if kind == 'switch':
            ax.plot(*zip(ci + nrm, cj + nrm), '-', color=ML, lw=1.0, zorder=3); ax.plot(*zip(ci - nrm, cj - nrm), '-', color=MM, lw=1.0, zorder=3)
        elif kind in ('ML', 'MM'):
            ax.plot(*zip(ci, cj), '-', color=ML if kind == 'ML' else MM, lw=1.0, zorder=3)

    cells = [(np.array([28.6, 15.2]), 0.3), (np.array([22.6, 18.5]), 1.1), (np.array([29.8, 20.6]), 2.0), (np.array([23.0, 10.2]), 0.7),
             (np.array([29.6, 9.3]), 1.6), (np.array([19.0, 24.5]), 0.2), (np.array([18.3, 14.3]), 2.5)]
    img_src = [(np.array([0.6, 16.4]), 0.9), (np.array([4.8, 21.0]), 1.9)]          # in-cell positions (x << L), seen through the x = L face
    mols = [mol_atoms(c, p) for c, p in cells]
    imgs = [[q + np.array([L, 0.0]) for q in mol_atoms(c, p)] for c, p in img_src]
    foc = max(mols[0], key=lambda q: q[0])          # focal atom (a1, a2): the atom of the focal molecule closest to the face
    ci = mols[0][0]                                 # focal molecule (a3) / solute (a4)

    # --- a1: MLIP
    a = A[0]
    frame(a, 'ML (PET, MACE)', ML, 'atom pairs within $r_c$ (~6 Å),\nghost atoms included;\nopen: atoms of cut molecules', ML)
    a.add_patch(Circle(foc, R_C, fc=ML, alpha=0.10, ec=ML, lw=0.8, ls='--', zorder=1))
    n_in = n_ghost = 0; cut = []
    for k, at in enumerate(mols + imgs):
        inside = [np.linalg.norm(q - foc) <= R_C for q in at]
        for q, ins in zip(at, inside):
            if ins and np.linalg.norm(q - foc) > 1e-9:
                a.plot(*zip(foc, q), '-', color=ML, lw=0.6, zorder=3); n_in += 1; n_ghost += bool(q[0] >= L)
        glyph_wrapped(a, at) if k >= len(mols) else glyph(a, at)
        if 0 < sum(inside) < len(at):
            cut.append(at)
            for q, ins in zip(at, inside):
                if not ins:
                    a.plot(*q, 'o', ms=3.6 if q is at[0] else 2.6, mfc='w', mec=ML, mew=0.7, zorder=5)
    a.plot(*foc, 'o', ms=5.5, mfc='none', mec=ML, mew=0.9, zorder=6)
    ringlab(a, foc, ((R_C, ML, '$r_c$', 235),))
    print(f'  pictogram MLIP: r_c {R_C} A; {n_in} edges from the focal atom, {n_ghost} to ghost atoms; {len(cut)} molecules cut')
    assert n_ghost > 0 and cut
    lab(a, '(a)')

    # --- a2: full CGenFF (CHARMM): atom pairs, LJ switched 10-12 A, PME real space (+ reciprocal sum over all images), intramolecular 1-2/1-3 excluded
    a = A[1]
    frame(a, 'MM (CGenFF, CHARMM)', MM, 'atom pairs, LJ switched 10-12 Å,\nPME electrostatics;\n1-2/1-3 pairs excluded (dashed)', MM)
    a.add_patch(Circle(foc, LJ_ON, fill=False, ec=MM, lw=0.8, ls=':', zorder=1)); a.add_patch(Circle(foc, LJ_OFF, fill=False, ec=MM, lw=0.8, zorder=1))
    n_e = 0
    for k, at in enumerate(mols + imgs):
        own = k == 0
        for q in at:
            dd = np.linalg.norm(q - foc)
            if dd < 1e-9:
                continue
            if own:
                a.plot(*zip(foc, q), ls=(0, (1.5, 1.2)), color='0.45', lw=0.7, zorder=3)
            elif dd <= LJ_OFF:
                a.plot(*zip(foc, q), '-', color=MM, lw=0.45, alpha=0.7, zorder=2); n_e += 1
        glyph_wrapped(a, at) if k >= len(mols) else glyph(a, at)
    a.plot(*foc, 'o', ms=5.5, mfc='none', mec=MM, mew=0.9, zorder=6)
    ringlab(a, foc, ((LJ_ON, MM, '10', 200), (LJ_OFF, MM, '12', 128)))
    print(f'  pictogram CGenFF: {n_e} atom-pair edges within {LJ_OFF} A of the focal atom (window only)')

    # --- a3: ML/MM liquids (this work)
    a = A[2]
    frame(a, 'ML/MM (DCM, acetone)', '0.15', 'whole-molecule pairs (centroid\nminimum image): ML < 4.5 Å,\nswitch to 6 Å, CGenFF to 10.5/11 Å', '0.15')
    shell(a, ci)
    a.add_patch(Circle(ci, R_ACO, fill=False, ec=MM, lw=0.8, ls=':', zorder=1)); a.add_patch(Circle(ci, R_DCM, fill=False, ec=MM, lw=0.8, zorder=1))
    kinds = []
    for k, at in enumerate(mols[1:] + imgs):
        isimg = k >= len(mols) - 1
        cj = at[0]; d_ = np.linalg.norm(cj - ci)
        assert np.linalg.norm((cj - ci) - L * np.round((cj - ci) / L) - (cj - ci)) < 1e-9   # the drawn copy is the minimum image (whole molecule)
        kind = 'ML' if d_ < R_ML else 'switch' if d_ < R_SW else 'MM' if d_ < R_ACO else 'none'
        kinds.append(kind); pair_line(a, ci, cj, kind)
        glyph(a, at, ec='0.55' if isimg else 'k', fc='none' if isimg else 'k')
    glyph(a, mols[0]); a.plot(*ci, 'o', ms=7, mfc='none', mec='k', mew=0.6, zorder=5)
    ringlab(a, ci, ((R_ML, ML, '4.5', 205), (R_SW, '0.35', '6.0', 152), (R_ACO, MM, '10.5', 238), (R_DCM, MM, '11', 128)))
    print(f'  pictogram ML/MM: pair kinds {kinds}')
    assert {'ML', 'switch', 'MM'} <= set(kinds) and kinds[len(mols) - 1] == 'ML'   # the whole-molecule image straddling the face is an ML pair

    # --- a4: ML/MM/MM (Kow): solute ML (caramel), solvent classical (teal glyphs); solute-solvent pairs as in a3; solvent-solvent classical atom pairs
    a = A[3]
    frame(a, 'ML/MM/MM (Kow)', '0.15', 'solute ML (orange);\nsolute-solvent as ML/MM;\nsolvent-solvent classical\n(CGenFF/TIP3P, blue-green)', '0.15')
    shell(a, ci)
    for k, at in enumerate(mols[1:] + imgs):
        isimg = k >= len(mols) - 1
        cj = at[0]; d_ = np.linalg.norm(cj - ci)
        kind = 'ML' if d_ < R_ML else 'switch' if d_ < R_SW else 'MM'
        pair_line(a, ci, cj, kind)
        glyph(a, at, ec=MM, fc='none' if isimg else MM)
    for i_, j_ in ((1, 3), (1, 5), (3, 6), (2, 4)):      # a few solvent-solvent pairs, drawn as classical atom pairs (no ML)
        if np.linalg.norm(mols[i_][0] - mols[j_][0]) < 10:
            for q in mols[i_][:2]:
                for r_ in mols[j_][:2]:
                    a.plot(*zip(q, r_), '-', color=MM, lw=0.4, alpha=0.6, zorder=2)
    glyph(a, mols[0], ec=ML, fc=ML); a.plot(*ci, 'o', ms=7, mfc='none', mec=ML, mew=0.7, zorder=5)
    ringlab(a, ci, ((R_ML, ML, '4.5', 205), (R_SW, '0.35', '6.0', 152)))

    # (b) image-invariance strip plot removed (review round 2, 20 Nov): numbers stay in SI Table si:tab:pbc

    # ---------------- (b) NVE: top = the 1 ns runs (n = 1 per liquid); bottom = 64-bit replicas of both engines (repeats_band)
    sc = GridSpecFromSubplotSpec(2, 2, subplot_spec=bot[0], height_ratios=[1.5, 0.9], hspace=0.95, wspace=0.10)
    st_ = GridSpecFromSubplotSpec(1, 3, subplot_spec=sc[0, :], width_ratios=[0.70, 1.50, 0.90], wspace=0.38)
    c = fig.add_subplot(st_[0]); c2 = fig.add_subplot(st_[1]); c3 = fig.add_subplot(st_[2])
    # Top row: 1 ns NVE runs, one fitted trace per run (each referenced to its own fit intercept), no pooling across runs/engines.
    #   c  (left):  the original run per liquid (r0, pbc_c_nve_drift.csv; CHARMM/MLpot), old scale and numbers unchanged (rng3);
    #   c2 (right): the independent repeats pbc_c_nve_drift_rep_<mol>_<rk>.csv (header '# engine=...; run=...'), own y-range,
    #               colour = engine (as the 64-bit replica row), line style = liquid; per-run slope +- moving-block bootstrap SE.
    # Repeat CSVs written at a finer stride than r0 (JAX-MD: 0.25 ps) are taken at r0's 0.75 ps stride, so the 60-sample bootstrap
    # blocks (45 ps) and 40-sample display bins (30 ps) are the same in time for every run.
    import glob, re, json
    try:   # refresh the CHARMM repeat CSVs from the live run logs (manifest runs only), when the run directory is reachable
        from nve_repeats_to_csv import sync as _nve_sync
        _nve_sync(quiet=False)
    except Exception as e_:
        print(f'  NVE repeats: sync skipped ({type(e_).__name__}: {e_})')
    ENGC = {'CHARMM/MLpot': ROLE['charmm'], 'JAX-MD': ROLE['jaxmd']}
    N = load('pbc_c_nve_drift.csv')
    RUNS = {'DCM': [], 'acetone': []}
    for liq in RUNS:
        RUNS[liq].append(dict(rid='r0', engine='CHARMM/MLpot', src='pbc_c_nve_drift.csv', complete=True,
                              t=col(N, 't_ns', sel=lambda r: r['liquid'] == liq), y=col(N, 'dE_per_mol_kcal', sel=lambda r: r['liquid'] == liq),
                              T=col(N, 'T_K', sel=lambda r: r['liquid'] == liq)))
    dt0 = np.median(np.diff(RUNS['DCM'][0]['t']))
    try:    # runs flagged excluded in the manifest are never plotted
        EXCL = {(e['mol'], e['rk']) for e in json.load(open('/mmhome/boittier/home/metatomic-runs/analysis/nve_1ns_repeats/manifest.json'))['runs'] if e.get('excluded')}
    except Exception:
        EXCL = {('dcm', 'r1')}
    for f in sorted(glob.glob(FD + 'pbc_c_nve_drift_rep_*.csv')):
        hdr = open(f).readline(); eng = re.search(r'engine=([^;]+)', hdr); rid = re.search(r'run=([^;]+)', hdr); cpl = re.search(r'complete=(\d)', hdr)
        R_ = load(os.path.basename(f))
        if not R_:
            continue
        liq = R_[0]['liquid']; t_ = col(R_, 't_ns'); y_ = col(R_, 'dE_per_mol_kcal'); T_ = col(R_, 'T_K')
        k_ = max(1, int(round(dt0 / np.median(np.diff(t_)))))
        t_, y_, T_ = t_[::k_], y_[::k_], T_[::k_]
        if t_[-1] < 0.10:   # too short for the t >= 0.05 ns fit + 60-sample block bootstrap: not shown yet
            print(f'  NVE {liq} {os.path.basename(f)}: only {t_[-1] * 1e3:.1f} ps so far -- not plotted yet'); continue
        e_ = eng.group(1).strip() if eng else '?'
        rk_ = rid.group(1).strip() if rid else ''
        if (R_[0]['liquid'] == 'DCM' and ('dcm', rk_) in EXCL) or ('r1' == rk_ and R_[0]['liquid'] == 'DCM' and ('dcm', 'r1') in EXCL):
            print(f'  NVE {os.path.basename(f)}: excluded in the manifest -- not plotted'); continue
        prec = 'f64' if re.search(r'x64', rk_) else 'f32' if e_ == 'JAX-MD' else 'ml'   # ML precision of the JAX-MD fast-path runs
        RUNS[liq].append(dict(rid=rid.group(1).strip() if rid else os.path.basename(f), engine=e_, src=os.path.basename(f), stride=k_,
                              t=t_, y=y_, T=T_, prec=prec, complete=(t_[-1] >= 0.999) if cpl is None else cpl.group(1) == '1'))

    def _fit(t, y, rng):
        m = t >= 0.05
        tt, yy = t[m], y[m]
        p = np.polyfit(tt, yy, 1)
        # moving-block bootstrap of (t,y) pairs (block = 60 samples = 45 ps) for the slope SE (OLS SE would ignore autocorrelation)
        nb = 60; starts = np.arange(0, len(tt) - nb); sl = []
        for _ in range(1000):
            idx = np.concatenate([np.arange(s, s + nb) for s in rng.choice(starts, int(np.ceil(len(tt) / nb)))])[:len(tt)]
            sl.append(np.polyfit(tt[idx], yy[idx], 1)[0])
        se = np.std(sl, ddof=1)
        nbin = 40; nn = len(tt) // nbin
        tb = tt[:nn * nbin].reshape(nn, nbin).mean(1); yb = ((yy - p[1]) * 1e3)[:nn * nbin].reshape(nn, nbin).mean(1)
        return dict(tt=tt, yy=yy, p=p, se=se, tb=tb, yb=yb, m=m)

    rng3 = np.random.default_rng(1); rngr = np.random.default_rng(2)   # rng3: original runs (numbers unchanged); rngr: repeats
    for liq in RUNS:   # same rng3 draw order as before (DCM, then acetone)
        RUNS[liq][0].update(_fit(RUNS[liq][0]['t'], RUNS[liq][0]['y'], rng3))
    for liq in RUNS:
        for r in RUNS[liq][1:]:
            r.update(_fit(r['t'], r['y'], rngr))
    LS = {'DCM': '-', 'acetone': '--'}; NM = {'DCM': 308, 'acetone': 266}
    for liq, RL in RUNS.items():
        for r in RL:
            tt, yy, p, se = r['tt'], r['yy'], r['p'], r['se']
            print(f'  NVE {liq} {r["rid"]} ({r["engine"]}, {r.get("prec", "ml")}, {r["src"]}, t_end {r["t"][-1]:.3f} ns, stride {r.get("stride", 1)}): slope={p[0]:.3e} +- {se:.1e} kcal/mol/ns/molecule '
                  f'(block bootstrap; OLS SE {np.sqrt(((yy-np.polyval(p,tt))**2).sum()/(len(tt)-2)/((tt-tt.mean())**2).sum()):.1e}); '
                  f'intercept(initial offset)={p[1]:.4f}; residual sd={np.std(yy-np.polyval(p,tt)):.2e}; <T>(t>=0.05 ns)={r["T"][r["m"]].mean():.1f} K; n_mol={NM[liq]}')
    partial = [f"{liq} {r['rid']} to {r['t'][-1]:.3f} ns" for liq, RL in RUNS.items() for r in RL if not r.get('complete', True)]
    if partial:   # runs still in progress (or crashed): dotted lines in the figure
        print('  NVE 1 ns panel: PARTIAL -- ' + ', '.join(partial))
    # colour = engine/precision; float32 fast-path runs are drawn faint (alpha 0.4) behind the float64 and CHARMM runs; dotted = partial trace
    ALPHA_F32 = 0.4

    def _style(liq, r):
        cc = ENGC.get(r['engine'], '0.3'); al = ALPHA_F32 if r.get('prec') == 'f32' else 1.0
        if 'crashed' in r['rid']:
            al = 0.6
        ls = LS[liq] if r.get('complete', True) else ':'
        return cc, al, ls

    def _panel(ax, runs, title, ncol, ytxt0, dy, fs, title_kw=dict(loc='right')):
        lo, hi = 0, 0
        for liq, r in runs:
            cc, al, ls = _style(liq, r); tt, p, se = r['tt'], r['p'], r['se']
            tf = np.linspace(0.05, tt[-1], 50)
            ax.plot(r['tb'], r['yb'], ls=ls, color=cc, lw=0.8 if al == 1 else 0.7, alpha=al, zorder=3 if al == 1 else 2)
            ax.fill_between(tf, (p[0] - se) * (tf - tt.mean()) * 1e3 + (p[0] * tt.mean()) * 1e3, (p[0] + se) * (tf - tt.mean()) * 1e3 + (p[0] * tt.mean()) * 1e3,
                            color='k', alpha=0.12 * (1 if al == 1 else 0.7), lw=0, zorder=4)   # slope +-SE pivoting about the window centre
            ax.plot(tt, (np.polyval(p, tt) - p[1]) * 1e3, ls=ls, color='k', lw=0.7, alpha=max(al, 0.5), zorder=5)
            lo = min(lo, r['yb'].min()); hi = max(hi, r['yb'].max())
        span = hi - lo
        nrow = int(np.ceil(len(runs) / ncol))
        equil_span(ax, 0, 0.05)
        ax.set_xlim(0, 1.0); ax.set_ylim(lo - 0.1 * span, hi + (nrow * dy / (1 - nrow * dy - 0.05) + 0.05) * span)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_xlabel('t (ns)', labelpad=1)
        ax.text(0.97, 0.02, title, transform=ax.transAxes, fontsize=5.8, color='0.35', ha='right', va='bottom')
        from matplotlib.ticker import MaxNLocator
        ax.set_yticks([v for v in MaxNLocator(3, steps=[1, 2, 5, 10]).tick_values(lo, hi) if max(lo, -0.1 * span) <= v <= hi + 0.1 * span])   # ticks over the data range only
        for n_, (liq, r) in enumerate(runs):
            cc, al, ls = _style(liq, r)
            col_, row_ = divmod(n_, nrow) if ncol > 1 else (0, n_)
            x0_ = 0.02 + col_ * (0.49 if ncol > 1 else 0.0); yy_ = ytxt0 - dy * row_
            ax.plot([x0_, x0_ + 0.05], [yy_, yy_], ls=ls, color=cc, alpha=al, lw=1.0, transform=ax.transAxes)
            ax.text(x0_ + 0.065, yy_, rf'${r["p"][0] * 1e4:+.1f}\pm{r["se"] * 1e4:.1f}$'.replace('-', '−'), transform=ax.transAxes, fontsize=fs, va='center', color=cc, alpha=max(al, 0.55))

    first = [(liq, RUNS[liq][0]) for liq in RUNS]
    rest = [(liq, r) for liq in RUNS for r in RUNS[liq][1:]]
    mid = [(liq, r) for liq, r in rest if r.get('prec') != 'f32']      # CHARMM/MLpot repeats and float64 JAX-MD
    f32 = [(liq, r) for liq, r in rest if r.get('prec') == 'f32']     # float32 fast-path JAX-MD
    mid.sort(key=lambda lr: (lr[0] != 'DCM', lr[1]['engine'] != 'CHARMM/MLpot'))   # DCM column first, then acetone
    _panel(c, first, '', 1, 0.90, 0.12, 5.2)
    _panel(c2, mid, '', 2, 0.90, 0.105, 5.0)
    _panel(c3, f32, '', 1, 0.90, 0.12, 5.0)
    print('  NVE 1 ns panel engines: ' + ', '.join(f"{liq} {r['rid']}:{r['engine']}:{r.get('prec', 'ml')}" for liq in RUNS for r in RUNS[liq]))
    # header across the top row: quantity of the numbers + colour key of the engines/precisions (as the 64-bit replica row)
    rr0 = fig.canvas.get_renderer()
    x00 = c.get_position().x0 - 0.028; yh0 = c.get_position().y1 + 0.038
    t_ = fig.text(x00 + 0.03, yh0 + 0.024, r'1 ns; slope ($10^{-4}$ kcal mol$^{-1}$ ns$^{-1}$); dotted: partial', ha='left', va='bottom', fontsize=6.6, color='0.2')
    xh0 = x00
    for s_, c_ in (('CHARMM/MLpot', ROLE['charmm']), ('JAX-MD float64', ROLE['jaxmd']), ('JAX-MD float32', ROLE['jaxmd'])):
        t_ = fig.text(xh0, yh0, s_, ha='left', va='bottom', fontsize=6.6, color=c_, alpha=1.0 if '32' not in s_ else 0.5)
        xh0 += t_.get_window_extent(rr0).width / fig.bbox.width + 0.007
    fig.text(x00, yh0 + 0.024, '(b)', ha='left', va='bottom', fontsize=8, fontweight='bold')
    # replicas
    ENG = (('CHARMM/MLpot', ROLE['charmm'], 'CHARMM'), ('JAX-MD', ROLE['jaxmd'], 'JAX-MD'))
    axr = []
    for j, (mol, name, tmax) in enumerate((('DCM', 'DCM', 50), ('ACO', 'acetone', 40))):
        ax = fig.add_subplot(sc[1, j], sharey=axr[0] if axr else None); axr.append(ax)
        R = nve_replicas(mol)
        for k, (eng, cc, short) in enumerate(ENG):
            ser = [(t, y) for t, y, _ in R[eng]]
            st = repeats_band(ax, ser, cc, smooth=8, mean_lw=1.1)   # 2 ps running mean (8 x 0.25 ps)
            sl = np.array([np.polyfit(t / 1000, y * 1e-3, 1)[0] for t, y in ser]); rsd = np.array([np.std(y) for t, y in ser])
            print(f'  NVE replicas {mol} {eng}: n={len(ser)} ({", ".join(i for _, _, i in R[eng])}); slope mean {sl.mean():+.2e} +- {sl.std(ddof=1)/np.sqrt(len(sl)):.1e} (SE) '
                  f'kcal/mol/ns/molecule; per-run sd of E/N {rsd.mean():.2f}e-3 kcal/mol (0.25 ps samples)')
        ax.set_xlim(0, tmax); ax.set_xticks([0, 20, 40])
        ax.set_title(f'{name}, n = {len(R[ENG[0][0]])}', fontsize=7, pad=2)
        ax.set_xlabel('t (ps)', labelpad=1)
        if j:
            ax.tick_params(labelleft=False)
        else:
            pass
    axr[0].set_ylim(-1.25, 2.0); axr[0].set_yticks([-1, 0, 1])
    # one y label for the whole column (same quantity and unit in both rows)
    y0_, y1_ = axr[0].get_position().y0, c.get_position().y1
    fig.text(c.get_position().x0 - 0.052, 0.5 * (y0_ + y1_), r'$\Delta E/N$ ($10^{-3}$ kcal mol$^{-1}$)', rotation=90, ha='center', va='center', fontsize=7.5)
    xh, yh = axr[0].get_position().x0 - 0.028, axr[0].get_position().y1 + 0.038
    rr = fig.canvas.get_renderer()
    for s_, c_ in (('64-bit replicas:', '0.2'), ('CHARMM', ROLE['charmm']), ('JAX-MD', ROLE['jaxmd'])):
        t_ = fig.text(xh, yh, s_, ha='left', va='bottom', fontsize=7, color=c_)
        xh += t_.get_window_extent(rr).width / fig.bbox.width + 0.008

    # ---------------- (c) dimer scan
    d = fig.add_subplot(bot[1])
    D = load('pbc_d_dimer_scan_ref_ml.csv'); H = load('pbc_d_dimer_scan_cgenff_hybrid.csv')
    d.axvspan(4.5, 6.0, color='0.90', lw=0, zorder=0)
    d.axhline(0, color='0.8', lw=0.5, zorder=0)
    holes = {}
    for mol, ls in (('DCM', '-'), ('acetone', '--')):
        sel = lambda x, mol=mol: x['molecule'] == mol
        r = col(D, 'R_centroid_A', sel); o = np.argsort(r)
        d.plot(r[o], col(D, 'E_ref_PET_OMol_L_min_over_angle', sel)[o], color=REF, ls=ls, lw=1.2, zorder=5)
        d.plot(r[o], col(D, 'E_ML_student_min_over_angle', sel)[o], color=ML, ls=ls, lw=1.0, zorder=4)
        rh = col(H, 'R_centroid_A', sel); oh = np.argsort(rh)
        d.plot(rh[oh], col(H, 'E_CGenFF_min_over_angle', sel)[oh], color=MM, ls=ls, lw=1.0, zorder=2)
        eh = col(H, 'E_hybrid_min_over_angle', sel)[oh]
        d.plot(rh[oh], eh, color=HY, ls=ls, lw=1.0, zorder=3)
        er = col(D, 'E_ref_PET_OMol_L_min_over_angle', sel); em = col(D, 'E_ML_student_min_over_angle', sel); ec = col(H, 'E_CGenFF_min_over_angle', sel)
        print(f'  dimer {mol}: ref min {er.min():.2f} at {r[np.argmin(er)]:.1f} A; ML min {em.min():.2f} at {r[np.argmin(em)]:.1f} A; CGenFF min {ec.min():.2f} at {rh[np.argmin(ec)]:.1f} A; hybrid min {eh.min():.2f} at {rh[oh][np.argmin(eh)]:.1f} A')
        for R0 in (3.0, 3.2, 3.4):
            print(f'    R={R0:.1f}: ref {er[np.isclose(r, R0)][0]:7.2f}  ML {em[np.isclose(r, R0)][0]:7.2f}  hybrid {eh[np.isclose(rh[oh], R0)][0]:7.2f}  CGenFF {ec[np.isclose(rh, R0)][0]:7.2f}')
        # a 'hole': the ML energy turns over (falls again) towards short range while the reference keeps rising
        ro = r[o]; emo = em[o]; ero = er[o]
        k_ = [n for n in range(1, len(ro)) if ro[n] <= 3.6 and emo[n - 1] < emo[n] and ero[n - 1] > ero[n]]
        holes[mol] = (ro, emo, k_)
    assert holes['DCM'][2] and not holes['acetone'][2], holes   # only DCM turns over in this scan
    d.set_xlim(3.0, 8.0); d.set_ylim(-5, 3)
    d.set_xlabel(r'centroid distance $R_{AB}$ (Å)', labelpad=1); d.set_ylabel(r'$E_{\rm int}$ (kcal mol$^{-1}$)')
    d.text(5.25, 0.25, 'switch', fontsize=7, ha='center', va='bottom', color='0.35')
    # holes: DCM ML (and hybrid = ML below 4.5 A) fall back to ~0 at R = 3.0-3.2 A while the reference rises to 39-75 kcal/mol
    ro, emo, k_ = holes['DCM']
    for x0, y0 in ((3.045, 1.3), (3.012, 1.95)):
        d.annotate('', xy=(x0, y0), xytext=(4.0, 2.4), arrowprops=dict(arrowstyle='->', lw=0.7, color=ML, shrinkA=0, shrinkB=1.5), zorder=7)
    _ctext(d, 4.03, 2.4, 'holes (DCM ML, hybrid),\nsee DMC figure; reference 39\nand 75 kcal mol$^{-1}$ at 3.2, 3.0 Å',
           ML, ha='left', va='center', fontsize=7, linespacing=1.0, zorder=7)
    h = [Line2D([], [], color=REF, lw=1.2), Line2D([], [], color=ML, lw=1.0), Line2D([], [], color=MM, lw=1.0), Line2D([], [], color=HY, lw=1.0)]
    leg = d.legend(h, ['PET-OMol-L', 'ML', 'CGenFF', 'hybrid'], ncol=2, loc='lower right', frameon=False,
                   handlelength=1.6, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2, fontsize=7)
    _colour_legend_text(leg, [REF, ML, MM, HY])
    # molecule identity by line style, labelled directly on the curves
    d.text(7.95, 0.15, 'DCM (solid)', fontsize=7, color='0.2', ha='right', va='bottom')
    d.text(7.95, -2.0, 'acetone (dashed)', fontsize=7, color='0.2', ha='right', va='top')
    lab(d, '(c)')
    finish(fig, 'fig01_pbc_validation', None)


# =====================================================================================================
# FIG. 4  acetone charges
# =====================================================================================================
def fig4():
    # Fig. 4 (manuscript Fig. 5) uses the manuscript palette (figstyle.ROLE): fixed charges teal, fine-tuned DCMnet n=3 / n=4 plum tints,
    # nuclear-charge controls amber (one global set) and moss (conformation-dependent).  The released (QM9) DCMnet is no longer shown.
    sys.path.insert(0, ROOT)
    from figstyle import ROLE, apply_palette
    apply_palette()
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7})
    MM, HY, C_FT4 = ROLE['q_fixed'], ROLE['q_ft3'], ROLE['q_ft4']
    C_GLOB, C_GLOB_T, C_CD = ROLE['lam'], '#8C6A0E', ROLE['jaxmd']
    C_DF = ROLE['charmm']     # DCMnet fitted to dimer dESP (a different model from the monomer-fitted n=3 in (b), (d)-(f))     # amber line / darker amber for text (contrast on white) / moss
    # 7.0 x 4.6 in: at \linewidth (6.5 in) and height <= 0.46\textheight (4.14 in) the figure prints at 0.90x, so 7 pt -> 6.3 pt
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[0.62, 1.55, 2.35], left=0.005, right=0.945, top=0.955, bottom=0.565, wspace=0.12)
    # ---------------- (a) charge sites of the fine-tuned n=3 DCMnet (best repeat, n3_cgenff) on one liquid-phase conformer
    a = fig.add_subplot(gs[0])
    d3 = np.load(DCMR + '../v2/charges_120.npz')
    ic = 0   # conformer index in the 120-monomer test set (approved)
    q = d3['q_n3_cgenff'][ic]; keep = np.abs(q) > 1e-6
    # POV-Ray render (renders/render_aco_c0_sites.py): atoms ghosted, sites caramel (q>0) / teal (q<0), radius ~ sqrt|q|
    from PIL import Image
    im = Image.open(DATA + 'renders/aco_c0_sites.png').convert('RGBA'); bb = im.split()[3].getbbox(); im = im.crop(bb)
    a.imshow(np.asarray(im), interpolation='lanczos'); a.set_xticks([]); a.set_yticks([])
    for s2 in a.spines.values():
        s2.set_visible(False)
    a.text(0.5, -0.03, r'site $q>0$', color=ROLE['mlmm'], transform=a.transAxes, ha='center', va='top', fontsize=7)
    a.text(0.5, -0.20, r'site $q<0$', color=ROLE['cgenff'], transform=a.transAxes, ha='center', va='top', fontsize=7)
    print(f'  fig4a: fine-tuned n=3 (n3_cgenff) conformer {ic}; n sites {keep.sum()}, |q| max {np.abs(q).max():.2f} e, sum q {q.sum():.1e}; POV-Ray render')
    lab(a, '(a)')

    # ---------------- (b) per-conformer ESP RMSE, one row per charge model (ridgeline), direct labels in the model colour
    b = fig.add_subplot(gs[1])
    base = np.genfromtxt(DCMR + 'esp_rmse_per_conformer.csv', delimiter=',', names=True)
    ft = np.genfromtxt(DCMR + 'esp_rmse_finetuned.csv', delimiter=',', names=True)
    assert np.array_equal(ft['conformer'], base['conformer'])
    NQ = load('charges_nuclear_per_conformer.csv')
    assert [int(r['conformer']) for r in NQ] == [int(x) for x in base['conformer']]
    assert np.abs(col(NQ, 'rmse_fixed') - base['rmse_fixed']).max() < 1e-5      # same conformers, same QM grids
    # 22 Nov 2026: + DCMnet n=1, n=2 (best repeats, same recipe; n=1 initialised from a non-released QM9 n=1 checkpoint) and kMDCM
    # (kernel MDCM, validation-selected sites per atom), from analysis/dcmnet_rescore/v2 (N12_KMDCM_22Nov.md)
    N12 = load('charges_n12_kmdcm_per_conformer.csv')
    assert [int(r['conformer']) for r in N12] == [int(x) for x in base['conformer']]
    C_FT1, C_FT2, C_KM, C_KM_T = ROLE['q_released'], ROLE['q_ft2'], ROLE['mlmm'], ROLE['mlmm']   # light plum, mid plum (n=1,2); caramel (kMDCM)
    C_FT1_T = ROLE['q_released_text']
    models = [('CGenFF, fixed', base['rmse_fixed'], MM, MM, 2.74),
              ('global nuclear $q$', col(NQ, 'rmse_global_nuclear'), C_GLOB, C_GLOB_T, 1.47),
              ('conf.-dep. nuclear $q$', col(NQ, 'rmse_condep_nuclear'), C_CD, C_CD, 1.16),
              ('kMDCM', col(N12, 'rmse_kmdcm'), C_KM, C_KM_T, 0.99),
              ('DCMnet $n$=1', col(N12, 'rmse_dcmnet1'), C_FT1, C_FT1_T, 1.25),
              ('DCMnet $n$=2, released', col(N12, 'rmse_dcmnet2'), C_FT2, C_FT2, 1.52),
              ('DCMnet $n$=2, earlier QM9', col(N12, 'rmse_dcmnet2_t2'), C_FT2, C_FT2, 1.21),   # dashed outline: older-checkpoint init
              ('DCMnet $n$=3', ft['rmse_dcmnet3'], HY, HY, 1.11),
              ('DCMnet $n$=4', ft['rmse_dcmnet4'], C_FT4, C_FT4, 1.18)]
    edges = np.linspace(0.6, 3.45, 58)
    hmax = max(np.histogram(v, edges)[0].max() for _, v, _, _, _ in models)
    nrow = len(models)
    for k, (name, v, c, ct, txt_ms) in enumerate(models):
        y0 = nrow - 1 - k; hh = np.histogram(v, edges)[0] / hmax * 0.92
        xs = np.repeat(edges, 2)[1:-1]; ys = y0 + np.repeat(hh, 2)
        b.fill_between(xs, y0, ys, color=c, alpha=0.25, lw=0); b.plot(xs, ys, color=c, lw=0.9, ls='--' if 'earlier' in name else '-')
        b.axhline(y0, color='0.85', lw=0.5, zorder=0)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        assert abs(m - txt_ms) < 0.0055, (name, m, txt_ms)       # = Table charges (best repeats for DCMnet); NB the table's 1.47 for the global set is 1.4647 (-> 1.46)
        b.plot([m, m], [y0, y0 + 0.95], color=c, lw=1.0, ls=':')
        s = f'{name}\n${m:.2f}\\pm{se:.2f}$'      # 8 rows: 6.5 pt, tight line spacing
        if k == 0:
            b.text(0.63, y0 + 0.52, s, color=ct, fontsize=6.4, ha='left', va='center', linespacing=0.9)
        else:
            assert np.percentile(v, 99) < 2.0, name      # labels sit right of every non-CGenFF distribution
            b.text(2.02, y0 + 0.52, s, color=ct, fontsize=6.4, ha='left', va='center', linespacing=0.9)
        print(f'  (b) {name}: {m:.3f} +- {se:.3f}; better than fixed on {100*np.mean(v < models[0][1]):.0f}% of conformers')
    b.set_xlim(edges[0], edges[-1]); b.set_ylim(-0.08, nrow + 0.05)
    b.set_yticks([]); b.spines['left'].set_visible(False)
    b.set_xlabel(r'ESP RMSE, 120 conformers (kcal mol$^{-1}$ e$^{-1}$)', labelpad=1)
    lab(b, '(b)')

    # ---------------- (c) dESP maps in the dimer plane: QM, fixed charges (0), DCMnet fitted to dESP of liquid dimers; + 19-dimer comparison
    sub = GridSpecFromSubplotSpec(2, 4, subplot_spec=gs[2], height_ratios=[1, 0.07], width_ratios=[1, 1, 1, 0.78], hspace=0.30, wspace=0.07)
    d = np.load(ESP + 'desp_aco_min.npz')
    Fz = np.load(FD + 'desp_dimerft_aco_min_plane.npz')
    shp = tuple(d['plane_shape']); mask = d['plane_mask']; Zs, Rs = d['Z'], d['R']
    ax_, ay_, c0 = d['plane_axes'][0], d['plane_axes'][1], d['plane_origin']
    h = (shp[0] - 1) * 0.1 / 2
    # sanity: index (i,j) <-> position c0 + ((i-n/2)*ax + (j-n/2)*ay)*0.1
    gp = d['plane_ang']; Pp = np.stack([(gp - c0) @ ax_, (gp - c0) @ ay_], 1)
    ii = np.flatnonzero(mask)[:200]
    ij = np.stack([ii // shp[1], ii % shp[1]], 1)
    pred = (ij - (shp[0] - 1) / 2) * 0.1
    assert np.abs(pred - Pp[:200]).max() < 0.06, np.abs(pred - Pp[:200]).max()
    QMp = d['dESP_qm_plane']; FTp = Fz['dESP_dimerft_released']
    lim = float(np.ceil(max(np.abs(QMp).max(), np.abs(FTp).max()) * 10) / 10)
    cm = plt.get_cmap('teal_caramel').copy(); cm.set_bad('0.88')
    ims = None
    summ = [r for r in csv.DictReader(open(ESP + 'desp_summary.csv')) if r['dimer'] == 'aco_min']
    rms_plane = float([r for r in summ if r['grid'] == 'plane'][0]['rms_qm']); rms_surf = float([r for r in summ if r['grid'] == 'surf'][0]['rms_qm'])
    rms_cg_plane = float([r for r in summ if r['grid'] == 'plane'][0]['rms_cgenff'])
    eint = float(summ[0]['E_int_uncp_kcal'])
    rmse = lambda x: float(np.sqrt(np.mean((x - QMp) ** 2)))
    maps = (('QM', QMp, 'k', f'RMS {rms_plane:.2f}'),
            ('fixed charges', d['dESP_cgenff_plane'], MM, f'RMSE {rmse(d["dESP_cgenff_plane"]):.2f}\n(= 0 map)'),
            (r'fitted to $\Delta$ESP', FTp, C_DF, f'RMSE {rmse(FTp):.2f}'))
    for k, (title, arr, tc, note) in enumerate(maps):
        ax = fig.add_subplot(sub[0, k])
        full = np.full(mask.shape, np.nan); full[mask] = arr
        ims = ax.imshow(full.reshape(shp).T, origin='lower', extent=[-h, h, -h, h], cmap=cm, vmin=-lim, vmax=lim, interpolation='nearest')
        Pa = np.stack([(Rs - c0) @ ax_, (Rs - c0) @ ay_], 1)
        for z_, ms, fc in ((6, 2.6, '0.25'), (8, 3.1, '0.25'), (1, 1.5, '0.8')):
            m = Zs == z_
            ax.plot(Pa[m, 0], Pa[m, 1], 'o', ms=ms, mfc=fc, mec='k', mew=0.3, zorder=3)
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=7, pad=2, color=tc)
        ax.text(0.5, 0.025, note, transform=ax.transAxes, fontsize=6.8, ha='center', va='bottom', color=tc, linespacing=0.95)
        if k == 0:
            ax.text(-0.02, 1.2, '(c)', transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
            ax.plot([-4.9, -2.9], [4.6, 4.6], '-', color='k', lw=0.8); ax.text(-3.9, 4.4, '2 Å', fontsize=6.8, ha='center', va='top')
    print(f'  (c) dimer-FT DCMnet (from released) on aco_min plane: rms {np.sqrt(np.mean(FTp**2)):.3f}, RMSE vs QM {rmse(FTp):.3f} (fixed charges: {rmse(d["dESP_cgenff_plane"]):.3f} = QM RMS), '
          f'Pearson {np.corrcoef(FTp, QMp)[0,1]:.2f}; vs CP-QM {np.sqrt(np.mean((FTp-Fz["dESP_qm_cp"])**2)):.3f}; from monomer-FT n=3: {rmse(Fz["dESP_dimerft_n3"]):.3f}; '
          f'colour limit +-{lim} (max|QM| {np.abs(QMp).max():.2f}, max|fit| {np.abs(FTp).max():.2f})')
    cax = fig.add_subplot(sub[1, :3])
    cb = fig.colorbar(ims, cax=cax, orientation='horizontal')
    cb.set_label(r'$\Delta$ESP = ESP(AB) $-$ ESP(A) $-$ ESP(B)  (kcal mol$^{-1}$ e$^{-1}$)', fontsize=7, labelpad=1)
    cb.ax.tick_params(labelsize=6.8)
    print(f'  dESP aco_min: plane RMS QM {rms_plane:.3f} (fixed {rms_cg_plane:.1e}), surface RMS QM {rms_surf:.3f}; E_int(uncp) {eint:.2f} kcal/mol')
    # 19 dimers: RMSE against QM of fixed charges (= RMS of QM dESP) and of the dESP-fitted DCMnet, paired per dimer
    S = load('desp_dimers19_ls.csv')
    qv, fv = col(S, 'qm'), col(S, 'res_dimerft'); ids = [r['id'] for r in S]
    e_ = fig.add_subplot(sub[0, 3])
    for x0, y0 in zip(qv, fv):
        e_.plot([0, 1], [x0, y0], color='0.7', lw=0.5, zorder=1)
    e_.plot(np.zeros_like(qv), qv, 'o', ms=2.8, mfc=MM, mec='none', zorder=2); e_.plot(np.ones_like(fv), fv, 'o', ms=2.8, mfc=C_DF, mec='none', zorder=2)
    kk = ids.index('0018')
    e_.plot([0, 1], [qv[kk], fv[kk]], 'o', ms=5, mfc='none', mec='k', mew=0.6, zorder=3)
    e_.set_xlim(-0.45, 1.45); e_.set_xticks([0, 1]); e_.set_xticklabels([f'fixed\n{qv.mean():.2f}', f'fitted\n{fv.mean():.2f}'], fontsize=6.8)
    for t_, cc in zip(e_.get_xticklabels(), (MM, C_DF)):
        t_.set_color(cc)
    e_.set_ylim(0, 1.25); e_.set_yticks([0, 0.5, 1.0]); e_.yaxis.tick_right(); e_.yaxis.set_label_position('right')
    e_.set_ylabel('RMSE vs QM', fontsize=6.8, labelpad=2)
    e_.set_title('19 dimers', fontsize=7, pad=2)
    print(f'  (c) 19 dimers (ls plane): fixed RMSE = QM RMS {qv.mean():.3f} +- {qv.std(ddof=1):.3f} (SD); dESP-fit {fv.mean():.3f} +- {fv.std(ddof=1):.3f}; '
          f'paired diff {np.mean(fv-qv):+.3f} +- {np.std(fv-qv, ddof=1)/np.sqrt(len(fv)):.3f} (SE); fit better on {np.sum(fv < qv)}/{len(fv)}; circled = 0018 (map)')

    # ---------------- row 2: point-wise analysis (distance dependence, 1/r)
    P = np.load(DCMR + 'esp_points_distance.npz', allow_pickle=False)
    VQ = P['V_qm']
    keys = [('V_fixed', 'CGenFF fixed', MM, '-'), ('V_ft3', 'DCMnet $n$=3', HY, '-'), ('V_ft4', 'DCMnet $n$=4', C_FT4, '-')]
    gs2 = GridSpec(1, 3, figure=fig, left=0.075, right=0.985, top=0.445, bottom=0.095, wspace=0.42)
    # (d) histogram of signed point errors
    d_ = fig.add_subplot(gs2[0]); ed = np.linspace(-14, 14, 113)
    for k, nm, c, ls_ in keys:
        e = P[k] - VQ
        d_.hist(e, bins=ed, histtype='step', color=c, lw=1.0, ls=ls_, density=True)
        print(f'  point error {nm}: mean {e.mean():+.2f}, SD {e.std():.2f}, 5-95% [{np.percentile(e,5):.1f},{np.percentile(e,95):.1f}], frac |e|<1: {100*np.mean(abs(e)<1):.0f}%')
    d_.set_yscale('log'); d_.set_ylim(3e-4, 2); d_.set_xlim(-14, 14)
    d_.set_xlabel(r'ESP error, model $-$ QM (kcal mol$^{-1}$ e$^{-1}$)', labelpad=1); d_.set_ylabel('density of grid points')
    d_.text(0.97, 0.97, f'{len(VQ):,} points', transform=d_.transAxes, ha='right', va='top', fontsize=6.8, color='0.35')
    for n_, (k, nm, c, _) in enumerate(keys):
        _ctext(d_, 0.03, 0.97 - 0.1 * n_, nm, c, transform=d_.transAxes, ha='left', va='top', fontsize=6.8)
    lab(d_, '(d)', dx=-0.12)
    # (e) RMS error vs distance to nearest atom
    e_ = fig.add_subplot(gs2[1]); eb = np.array([0.7, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 4.0]); ctr = 0.5 * (eb[1:] + eb[:-1])
    ix = np.digitize(P['d_atom'], eb) - 1
    def binrms(x):
        return np.array([np.sqrt(np.mean(x[ix == q] ** 2)) if (ix == q).sum() > 200 else np.nan for q in range(len(ctr))])
    sys.path.insert(0, str(REPO / 'scripts'))
    from esp_boot import binned_rms_boot
    cnt = np.array([(ix == q).sum() for q in range(len(ctr))]); okb = cnt > 200
    e_.plot(ctr, binrms(VQ), color='k', lw=1.2, ls=(0, (3, 1.5)))
    _ctext(e_, 0.97, 0.80, 'QM ESP (rms)', 'k', transform=e_.transAxes, ha='right', va='top', fontsize=6.8)
    for k, nm, c, ls_ in keys:
        est, lo, hi, _ = binned_rms_boot(P['conf'], ix, P[k] - VQ, len(ctr))
        est[~okb] = np.nan; lo[~okb] = np.nan; hi[~okb] = np.nan
        e_.plot(ctr, est, color=c, ls=ls_, lw=1.1, marker='o', ms=2.5); e_.fill_between(ctr, lo, hi, color=c, alpha=0.25, lw=0)
        print(f'  (e) {nm}: 95% conformer-bootstrap half-width / rms by bin: ' + ' '.join(f'{(h-l)/2/m:.2f}' for m, l, h in zip(est, lo, hi) if np.isfinite(m)))
    e_.set_yscale('log'); e_.set_xlabel(r'distance to nearest atom (Å)', labelpad=1); e_.set_ylabel(r'rms ESP (kcal mol$^{-1}$ e$^{-1}$)')
    e_.set_ylim(0.2, 300); e_.set_yticks([1, 10, 100])
    for n_, (k, nm, c, _) in enumerate(keys):
        _ctext(e_, 0.97, 0.97 - 0.1 * n_, nm, c, transform=e_.transAxes, ha='right', va='top', fontsize=6.8)
    e_.texts[0].set_y(0.97 - 0.1 * len(keys))
    lab(e_, '(e)', dx=-0.12)
    print('  rms by d_atom: ' + '; '.join(f'{c:.2f}: ' + ' '.join(f'{nm.split()[0]}{binrms(P[k]-VQ)[n]:.2f}' for k, nm, _, _ in keys) for n, c in enumerate(ctr)))
    # (f) far field on QM radial shells (no vdW-shell confound), from make_fig09_farfield.py
    sys.path.insert(0, ROOT)
    from make_fig09_farfield import farfield_panel
    import make_fig09_farfield as _ff; _ff.STYLE.update({'fixed': ('CGenFF fixed', MM, '-'), 'n3_cgenff': ('DCMnet $n$=3', HY, '-'), 'n4_qm': ('DCMnet $n$=4', C_FT4, '-')})
    f_ = fig.add_subplot(gs2[2]); farfield_panel(f_); f_.set_xlabel(r'distance from centre of mass (Å)', labelpad=1)
    for t_ in f_.texts:
        t_.set_fontsize(max(t_.get_fontsize(), 6.8))
        if t_.get_text() == 'ML/MM\nswitch':
            t_.set_y(0.03); t_.set_va('bottom')     # below the curves (the QM rms line crosses the top of the switch band)
    lab(f_, '(f)', dx=-0.12)
    finish(fig, 'fig09_dcmnet', None)
    return False, True


# =====================================================================================================
# FIG. 5  IR
# =====================================================================================================
def fig5():
    """Fig. 5 (IR hero) is drawn by make_fig07_ir.py from figdata/ir_redesign (analysis/ir_figure_2026-11-18); the former two-panel figure is superseded,
    its estimator panel is SI Fig. S16a (make_fig07_ir.py --ir-only budget)."""
    sys.path.insert(0, ROOT)
    import make_fig07_ir
    make_fig07_ir.main_fig()


if __name__ == '__main__':
    only = args.only.split(',')
    if 'fig2' in only: print('== Fig. 2'); fig2()
    if 'fig4' in only: print('== Fig. 4'); hr, hf = fig4(); print('render used:', hr, ' finetuned file used:', hf)
    if 'fig5' in only: print('== Fig. 5'); fig5()
