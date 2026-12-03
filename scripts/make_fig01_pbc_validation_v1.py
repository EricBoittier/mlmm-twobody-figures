"""Fig. 1 of manuscript v1 (PBC validation, fig:pbc): out/fig01_pbc_validation_v1.pdf.
v1 version of fig2() in make_figs_pbc_charges_ir.py (v0 Fig. 2): panel (a) without the (ML/MM)/MM schematic, a third NVE row with the
RI-MP2-trained models (stability gates; data/figdata/v1_fig01/gate_nve_*.csv) and the dimer scan of (c) against the RI-MP2 scan
(data/figdata/v1_fig01/scan_rimp2_min.csv, scan_ml_hybrid_dcm.csv). All other inputs are the v0 tables in data/.
Run:  python scripts/make_fig01_pbc_validation_v1.py.  Prints every annotated number."""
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
import figstyle as _fst; _fst.apply_scientific()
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
    fig = plt.figure(figsize=(7.0, 5.9))   # 3 Dec: +0.8 in for the RI-MP2-model NVE row; top block keeps its absolute size
    top = GridSpec(1, 1, figure=fig, left=0.005, right=0.995, top=0.8315, bottom=0.549)[0]
    bot = GridSpec(1, 2, figure=fig, width_ratios=[2.45, 2.75], left=0.060, right=0.990, top=0.470, bottom=0.065, wspace=0.22)
    # ---------------- (a) karml command line (names as in the v0.1.0 command registry): grey terminal strip, plain titles; karml in the ML colour, subcommand in the MM colour
    from matplotlib.patches import Rectangle
    ap = fig.add_axes([0.005, 0.8747, 0.990, 0.089]); ap.axis('off'); ap.set_xlim(0, 1); ap.set_ylim(0, 1)
    ap.add_patch(Rectangle((0, 0), 1, 1, fc='0.94', ec='none'))
    GROUPS = [(0.012, 'Data and training', ('normal-mode-sample', 'physnet-train')), (0.262, 'QM', ('pyscf-dft', 'pyscf-mp2', 'pyscf-evaluate')),
              (0.470, 'Active learning', ('active-learning', 'label-acquire', 'dmc')), (0.685, 'Simulation', ('md-system --backend pycharmm', 'md-system --backend jaxmd'))]
    cw = 6.6 * 0.602 / 72 / (0.990 * 7.0)      # width of one DejaVu Sans Mono character (axes fraction)
    for x_, t_, cmds_ in GROUPS:
        ap.text(x_ + (0.030 if x_ < 0.02 else 0), 1.06, t_, fontsize=7.5, ha='left', va='bottom')
        for k_, c_ in enumerate(cmds_):
            y_ = 0.80 - 0.30 * k_; sub_, _, flag_ = c_.partition(' '); pos_ = x_
            for w_, col_ in (('$', '0.45'), ('karml', ML), (sub_, MM), (flag_, '0.25')):
                if w_:
                    ap.text(pos_, y_, w_, fontsize=6.6, family='DejaVu Sans Mono', color=col_, ha='left', va='center', parse_math=False); pos_ += (len(w_) + 1) * cw
    fig.text(0.005, 0.9697, '(a)', fontsize=8, fontweight='bold', ha='left', va='bottom')
    # ---------------- (a) neighbour-list pictograms, to scale (Angstrom), one window for all four: the +x face of the central cubic cell
    # (L = 32 A) at x = 32 with the periodic image region beyond it; same molecules in every scheme.
    #  a1 MLIP (PET/MACE): atom-centred r_c, ghost atoms, molecules cut.  a2 full CGenFF (CHARMM): atom pairs, LJ switched 10-12 A, PME, bonded exclusions.
    #  a3 ML/MM liquids (this work): whole-molecule pairs by centroid minimum image; ML < 4.5, switch 4.5-6.0, CGenFF tail to 10.5 (acetone) / 11 (DCM) A.
    #  a4 ML/MM/MM (Kow): solute ML; solute-solvent pairs as a3 (ML < 4.5, switch 4.5-6, switched CGenFF/TIP3P beyond); solvent-solvent classical.
    from matplotlib.colors import to_rgb
    L = 32.0
    R_ML, R_SW, R_ACO, R_DCM, R_C, LJ_ON, LJ_OFF = 4.5, 6.0, 10.5, 11.0, 6.0, 10.0, 12.0
    XW, YW = (16.5, 43.0), (3.0, 28.0)
    sa = GridSpecFromSubplotSpec(1, 3, subplot_spec=top, wspace=0.05)
    A = [fig.add_subplot(sa[k]) for k in range(3)]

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
        ax.set_title(title, fontsize=7, pad=2, color=tcol)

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
    frame(a, 'ML', ML, 'atom pairs within $r_c$', ML)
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
    print(f'  pictogram MLIP: r_c {R_C} A; {n_in} edges from the focal atom, {n_ghost} to ghost atoms; {len(cut)} molecules cut')
    assert n_ghost > 0 and cut
    lab(a, '(b)')

    # --- a2: full CGenFF (CHARMM): atom pairs, LJ switched 10-12 A, PME real space (+ reciprocal sum over all images), intramolecular 1-2/1-3 excluded
    a = A[1]
    frame(a, 'MM', MM, 'atom pairs, LJ 10–12 Å, PME', MM)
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
    print(f'  pictogram CGenFF: {n_e} atom-pair edges within {LJ_OFF} A of the focal atom (window only)')

    # --- a3: ML/MM liquids (this work)
    a = A[2]
    frame(a, 'ML/MM', '0.15', 'whole-molecule pairs', '0.15')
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
    print(f'  pictogram ML/MM: pair kinds {kinds}')
    assert {'ML', 'switch', 'MM'} <= set(kinds) and kinds[len(mols) - 1] == 'ML'   # the whole-molecule image straddling the face is an ML pair

    # (b) image-invariance strip plot removed (review round 2, 20 Nov): numbers stay in SI Table si:tab:pbc

    # ---------------- (b) NVE: top = the 1 ns runs (n = 1 per liquid); bottom = 64-bit replicas of both engines (repeats_band)
    sc = GridSpecFromSubplotSpec(3, 2, subplot_spec=bot[1], height_ratios=[1.35, 1.0, 1.0], hspace=0.95, wspace=0.08)
    st_ = GridSpecFromSubplotSpec(1, 3, subplot_spec=sc[0, :], width_ratios=[0.70, 1.50, 0.90], wspace=0.38)
    c = fig.add_subplot(st_[0]); c2 = fig.add_subplot(st_[1]); c3 = fig.add_subplot(st_[2])
    # Top row: 1 ns NVE runs, one fitted trace per run (each referenced to its own fit intercept), no pooling across runs/engines.
    #   c  (left):  the original run per liquid (r0, pbc_c_nve_drift.csv; CHARMM/MLpot), old scale and numbers unchanged (rng3);
    #   c2 (right): the independent repeats pbc_c_nve_drift_rep_<mol>_<rk>.csv (header '# engine=...; run=...'), own y-range,
    #               colour = engine (as the 64-bit replica row), line style = liquid; per-run slope +- moving-block bootstrap SE.
    # Repeat CSVs written at a finer stride than r0 (JAX-MD: 0.25 ps) are taken at r0's 0.75 ps stride, so the 60-sample bootstrap
    # blocks (45 ps) and 40-sample display bins (30 ps) are the same in time for every run.
    import glob, re
    ENGC = {'CHARMM/MLpot': ROLE['charmm'], 'JAX-MD': ROLE['jaxmd']}
    N = load('pbc_c_nve_drift.csv')
    RUNS = {'DCM': [], 'acetone': []}
    for liq in RUNS:
        RUNS[liq].append(dict(rid='r0', engine='CHARMM/MLpot', src='pbc_c_nve_drift.csv', complete=True,
                              t=col(N, 't_ns', sel=lambda r: r['liquid'] == liq), y=col(N, 'dE_per_mol_kcal', sel=lambda r: r['liquid'] == liq),
                              T=col(N, 'T_K', sel=lambda r: r['liquid'] == liq)))
    dt0 = np.median(np.diff(RUNS['DCM'][0]['t']))
    EXCL = {('dcm', 'r1')}   # start defect (post-nudge contact 1.083 A): never plotted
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
        ax.set_xlim(0, 1.0); ax.set_ylim(lo - 0.1 * span, hi + 0.1 * span)
        ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_xlabel('t (ns)', labelpad=1)
        ax.text(0.97, 0.02, title, transform=ax.transAxes, fontsize=5.8, color='0.35', ha='right', va='bottom')
        from matplotlib.ticker import MaxNLocator
        ax.set_yticks([v for v in MaxNLocator(3, steps=[1, 2, 5, 10]).tick_values(lo, hi) if max(lo, -0.1 * span) <= v <= hi + 0.1 * span])   # ticks over the data range only
        for n_, (liq, r) in enumerate(runs):
            cc, al, ls = _style(liq, r)
            col_, row_ = divmod(n_, nrow) if ncol > 1 else (0, n_)
            x0_ = 0.02 + col_ * (0.49 if ncol > 1 else 0.0); yy_ = ytxt0 - dy * row_

    first = [(liq, RUNS[liq][0]) for liq in RUNS]
    rest = [(liq, r) for liq in RUNS for r in RUNS[liq][1:]]
    mid = [(liq, r) for liq, r in rest if r.get('prec') != 'f32']      # CHARMM/MLpot repeats and float64 JAX-MD
    f32 = [(liq, r) for liq, r in rest if r.get('prec') == 'f32']     # float32 fast-path JAX-MD
    mid.sort(key=lambda lr: (lr[0] != 'DCM', lr[1]['engine'] != 'CHARMM/MLpot'))   # DCM column first, then acetone
    _panel(c, first, '', 1, 0.90, 0.12, 5.2)
    _panel(c2, mid, '', 2, 0.90, 0.105, 5.2)
    _panel(c3, f32, '', 1, 0.90, 0.12, 5.0)
    for ax_, t__ in ((c, 'first runs'), (c2, 'repeats'), (c3, 'float32')):
        ax_.set_title(t__, fontsize=6.5, pad=2, color='0.25')
    print('  NVE 1 ns panel engines: ' + ', '.join(f"{liq} {r['rid']}:{r['engine']}:{r.get('prec', 'ml')}" for liq in RUNS for r in RUNS[liq]))
    # header across the top row: quantity of the numbers + colour key of the engines/precisions (as the 64-bit replica row)
    rr0 = fig.canvas.get_renderer()
    x00 = c.get_position().x0 - 0.028; yh0 = c.get_position().y1 + 0.038
    xh0 = x00 + 0.035
    for s_, c_ in (('CHARMM/MLpot', ROLE['charmm']), ('JAX-MD float64', ROLE['jaxmd']), ('JAX-MD float32', ROLE['jaxmd'])):
        t_ = fig.text(xh0, yh0, s_, ha='left', va='bottom', fontsize=6.6, color=c_, alpha=1.0 if '32' not in s_ else 0.5)
        xh0 += t_.get_window_extent(rr0).width / fig.bbox.width + 0.007
    fig.text(x00, yh0, '(d)', ha='left', va='bottom', fontsize=8, fontweight='bold')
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
        ax.set_title(f'{name}, 64-bit replicas, n = {len(R[ENG[0][0]])}', fontsize=6.6, pad=2)
        ax.set_xlabel('t (ps)', labelpad=1)
        if j:
            ax.tick_params(labelleft=False)
        else:
            pass
    axr[0].set_ylim(-1.25, 2.0); axr[0].set_yticks([-1, 0, 1])

    # ---- third row (3 Dec): RI-MP2-trained models (current checkpoints), 10 ps NVE after 20 ps NVT at 300 K from fresh Packmol starts
    #      (stability gates, JAX-MD fast path, float32 ML, 0.5 fs, 32 A box); every run drawn, mean +- SD / +- SE across checkpoints.
    #      Gate series: data/figdata/v1_fig01/gate_nve_<run>.csv (time_ps, total_energy_eV), runs and n_mol in gate_nve_index.csv
    #      (extract/v1/fig01_build_figdata.py, from the gate pbc_nve_jaxmd_nve.h5 files).
    G1 = DATA + 'figdata/v1_fig01/'
    EVK = 23.060548
    GIDX = list(csv.DictReader(open(G1 + 'gate_nve_index.csv')))
    def _gate(liq, cell):
        out = []
        for r_ in GIDX:
            if r_['liquid'] != liq or r_['cell'] != cell:
                continue
            g_ = np.loadtxt(G1 + r_['file'], delimiter=',', skiprows=1); t_ = g_[:, 0]
            e_ = g_[:, 1] * EVK / int(r_['n_mol']); out.append((t_, (e_ - e_.mean()) * 1e3, r_['run']))
        return out
    C112, C122 = ROLE['mlmm'], ROLE['q_ft3']
    GROWS = (('DCM', [('32/1/2', C112, _gate('DCM', '32/1/2')), ('32/2/2', C122, _gate('DCM', '32/2/2'))]),
             ('acetone', [('32/1/2', C112, _gate('acetone', '32/1/2'))]))
    axg = []
    for j, (name, sets) in enumerate(GROWS):
        ax = fig.add_subplot(sc[2, j], sharey=axr[0]); axg.append(ax)
        ntot = 0
        for lab_, cc, ser in sets:
            ser2 = [(t, y) for t, y, _ in ser]; ntot += len(ser2)
            if len(ser2) >= 2:
                repeats_band(ax, ser2, cc, smooth=10, mean_lw=1.1)   # 1 ps running mean (10 x 0.1 ps)
            else:
                k_ = np.ones(10) / 10
                for t, y in ser2:
                    ax.plot(t[4:4 + len(y) - 9], np.convolve(y, k_, mode='valid'), color=cc, lw=1.1)
            for t, y, i in ser:
                print(f'  NVE RI-MP2 {name} {lab_} {i}: sd(E/N) {np.std(y):.2f}e-3 kcal/mol, slope {np.polyfit(t / 1000, y * 1e-3, 1)[0]:+.2e} kcal/mol/ns/molecule')
        ax.set_xlim(0, 10); ax.set_xticks([0, 5, 10]); ax.set_xlabel('t (ps)', labelpad=1)
        ax.set_title(f'{name}, RI-MP2 models, n = {ntot}', fontsize=6.6, pad=2)
        if j:
            ax.tick_params(labelleft=False)
    axg[0].text(0.03, 0.95, '32/1/2', transform=axg[0].transAxes, ha='left', va='top', fontsize=6.4, color=C112)
    axg[0].text(0.30, 0.95, '32/2/2', transform=axg[0].transAxes, ha='left', va='top', fontsize=6.4, color=C122)
    # one y label for the whole column (same quantity and unit in all rows)
    y0_, y1_ = axg[0].get_position().y0, c.get_position().y1
    fig.text(c.get_position().x0 - 0.052, 0.5 * (y0_ + y1_), r'$\Delta E/N$ ($10^{-3}$ kcal mol$^{-1}$)', rotation=90, ha='center', va='center', fontsize=7.5)
    xh, yh = axr[0].get_position().x0 - 0.028, axr[0].get_position().y1 + 0.038
    rr = fig.canvas.get_renderer()
    for s_, c_ in ():
        t_ = fig.text(xh, yh, s_, ha='left', va='bottom', fontsize=7, color=c_)
        xh += t_.get_window_extent(rr).width / fig.bbox.width + 0.008

    # ---------------- (c) dimer scan
    d = fig.add_subplot(bot[0])
    D = load('pbc_d_dimer_scan_ref_ml.csv'); H = load('pbc_d_dimer_scan_cgenff_hybrid.csv')
    d.axvspan(4.5, 6.0, color='0.90', lw=0, zorder=0)
    d.axhline(0, color='0.8', lw=0.5, zorder=0)
    EV = 23.060548
    for mol, ls, key in (('DCM', '-', 'dcm'), ('acetone', '--', 'aco')):
        sel = lambda x, mol=mol: x['molecule'] == mol
        S1 = [r_ for r_ in csv.DictReader(open(DATA + 'figdata/v1_fig01/scan_rimp2_min.csv')) if r_['molecule'] == mol]   # RI-MP2 scan, axis y, min over angle
        Ru = np.array([float(r_['R_com_A']) for r_ in S1]); Em = np.array([float(r_['E_int_min_kcal']) for r_ in S1]); nEg = int(S1[0]['n_points_axis_y'])
        d.plot(Ru, Em, color=REF, ls=ls, lw=1.2, zorder=5)
        if key == 'dcm':   # ML pair term, CGenFF and switched hybrid on the RI-MP2 scan geometries (scan_ml_hybrid_v1.py, final 32/1/2 s2)
            q_ = np.genfromtxt(DATA + 'figdata/v1_fig01/scan_ml_hybrid_dcm.csv', delimiter=',', names=True)
            q_ = {'R': q_['R_com_A'], 'Emin_ml': q_['Emin_ml_kcal'], 'Emin_mm': q_['Emin_mm_kcal'], 'Emin_hy': q_['Emin_hy_kcal']}
            d.plot(q_['R'], q_['Emin_mm'], color=MM, ls=ls, lw=1.0, zorder=2)
            d.plot(q_['R'], q_['Emin_hy'], color=HY, ls=ls, lw=2.4, zorder=3, solid_capstyle='butt')
            d.plot(q_['R'], q_['Emin_ml'], color=ML, ls=ls, lw=1.0, zorder=4)
            for k_ in ('ml', 'mm', 'hy'):
                print(f'  dimer DCM {k_}: min {q_["Emin_" + k_].min():.2f} at {q_["R"][np.argmin(q_["Emin_" + k_])]:.1f} A')
        else:
            rh = col(H, 'R_centroid_A', sel); oh = np.argsort(rh)
            d.plot(rh[oh], col(H, 'E_CGenFF_min_over_angle', sel)[oh], color=MM, ls=ls, lw=1.0, zorder=2)
        print(f'  dimer {mol}: RI-MP2 min {Em.min():.2f} at {Ru[np.argmin(Em)]:.1f} A (y axis, {nEg} points)')
    d.set_xlim(3.0, 8.0); d.set_ylim(-5, 3)
    d.set_xlabel(r'centroid distance $R_{AB}$ (Å)', labelpad=1); d.set_ylabel(r'$E_{\rm int}$ (kcal mol$^{-1}$)')
    h = [Line2D([], [], color=REF, lw=1.2), Line2D([], [], color=ML, lw=1.0), Line2D([], [], color=MM, lw=1.0), Line2D([], [], color=HY, lw=2.4)]
    leg = d.legend(h, ['RI-MP2', 'ML', 'CGenFF', 'hybrid'], ncol=2, loc='lower right', frameon=False,
                   handlelength=1.6, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2, fontsize=7)
    _colour_legend_text(leg, [REF, ML, MM, HY])
    d.text(0.97, 0.95, '[TBD] acetone ML, hybrid', transform=d.transAxes, ha='right', va='top', fontsize=6.5, color='red')
    for ax_ in (c, c2, c3, axr[0]):
        pass
    # molecule identity by line style, labelled directly on the curves
    fig.text(0.005, yh0, '(c)', ha='left', va='bottom', fontsize=8, fontweight='bold')
    finish(fig, 'fig01_pbc_validation_v1', None)




if __name__ == '__main__':
    print('== Fig. 1 v1'); fig2()
