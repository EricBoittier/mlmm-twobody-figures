"""SI figures S01-S12 (+ fig02_data, fig03_engines) written to out/. Run:  python scripts/make_figs_si.py [fig02 S01 ... S12 fig03]
Style: mmml 'nature' preset, autumn-caramel Okabe semantic colours from figstyle.ROLE (ML/MM burnt caramel, CGenFF deep teal, reference black).
No panel uses placeholder data (the dummy() watermark helper is kept but not called).
Run:  python make_figs_si.py [name ...]   (no args = all)
"""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, json, glob, importlib.util, traceback
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from figstyle import apply_plot_style, ROLE, apply_palette
apply_plot_style('nature')
apply_palette()
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6.2, 'axes.titlesize': 7, 'lines.linewidth': 1.0, 'axes.linewidth': 0.6,
                     'pdf.fonttype': 42, 'savefig.dpi': 300})
ML, MM, K = ROLE['mlmm'], ROLE['cgenff'], ROLE['ref']
LRN = ROLE['q_ft3']                       # learned (E3x one-body) dipoles: learned/distributed charge-model colour
DCMC, ACOC = ROLE['dcm'], ROLE['acetone']   # molecule identity (where two molecules share one axes)
MR = DATA
H = MR + 'handoff/pbc_mlmm/'
AN = MR + 'analysis/'
TR = MR + 'training/acodcm/'
SI = OUTD
MAIN = OUTD
KC = r'(kcal mol$^{-1}$)'
KCA = r'(kcal mol$^{-1}$ Å$^{-1}$)'
DENS = 'caramel'   # sequential map (white -> caramel -> dark chocolate), registered by apply_palette()


def L(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def dummy(ax, t='DUMMY DATA'):
    ax.text(.5, .5, t, transform=ax.transAxes, ha='center', va='center', color='0.7', fontsize=14, rotation=25,
            weight='bold', zorder=0)


def note(ax, s, loc='tl', **kw):
    xy = {'tl': (0.04, 0.96, 'left', 'top'), 'tr': (0.96, 0.96, 'right', 'top'), 'bl': (0.04, 0.04, 'left', 'bottom'),
          'br': (0.96, 0.04, 'right', 'bottom')}[loc]
    ax.text(xy[0], xy[1], s, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=6, **kw)


def mae_rmse(a, b):
    d = np.asarray(a) - np.asarray(b)
    return np.abs(d).mean(), np.sqrt((d ** 2).mean())


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def parity(ax, x, y, lim=None, gs=70, unit='kcal/mol', pct=0.2):
    if lim is None:
        lo, hi = np.percentile(np.r_[x, y], [pct, 100 - pct]); pad = 0.05 * (hi - lo); lim = (lo - pad, hi + pad)
    hb = ax.hexbin(x, y, gridsize=gs, extent=(lim[0], lim[1], lim[0], lim[1]), bins='log', cmap=DENS, mincnt=1,
                   linewidths=0, rasterized=True)
    ax.plot(lim, lim, color=K, lw=0.5, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
    m, r = mae_rmse(x, y)
    note(ax, f'MAE {m:.3g}\nRMSE {r:.3g} {unit}\nn = {len(x):,}', 'tl')
    return hb


# ---------------------------------------------------------------------------------------------- shared data
def student_vs_teacher(mol):
    z = np.load(AN + f'parity_report/data/student_vs_teacher_{mol}.npz')
    return z


def split_forces(z):
    kind = np.repeat(z['kind'], z['N'])
    return kind, z['F_ref'], z['F_pred']


# ---------------------------------------------------------------------------------------------- fig02 data
def fig02():
    import matplotlib.image as mpimg
    fig = plt.figure(figsize=(7, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.1, 1.1])
    ln = {'dcm': ('DCM', 'dcm_clusters_multiseed_pet-omol-l_seedsplit_frags_v2'),
          'aco': ('Acetone', 'aco_clusters_multiseed_pet-omol-l_seedsplit_frags_v2')}
    EDGE = np.arange(2.5, 12.01, 0.25)
    for row, mol in enumerate(('dcm', 'aco')):
        name, d = ln[mol]
        ax = fig.add_subplot(gs[row, 0]); ax.axis('off')
        img = mpimg.imread(AN + f'si_figs/data_gen/renders/{mol}_box_md.png')
        ax.imshow(img); L(ax, 'ad'[row] if False else ('a', 'd')[row], dx=0.0, dy=0.98)
        ax.text(0.5, -0.02, f'{name}, periodic box (PET-MAD-xs MD frame)', transform=ax.transAxes, ha='center', va='top', fontsize=6)
        tr = np.load(TR + d + '/train.npz', allow_pickle=True); va = np.load(TR + d + '/valid.npz', allow_pickle=True)
        rt, rv = tr['r_com'][tr['kind'] == 1], va['r_com'][va['kind'] == 1]
        ax = fig.add_subplot(gs[row, 1])
        ax.hist(rt, EDGE, density=True, color=ROLE['dens'], alpha=0.9, lw=0, label=f'train (n = {len(rt):,})')
        ax.hist(rv, EDGE, density=True, histtype='step', color=K, lw=0.8, label=f'validation (n = {len(rv):,})')
        ax.set(xlabel=r'$R_{AB}$ (Å)', ylabel='density (Å$^{-1}$)'); ax.legend(frameon=False, loc='upper right')
        ax.axvline(6.0, color='0.5', lw=0.5, ls=':'); L(ax, ('b', 'e')[row])
        ax = fig.add_subplot(gs[row, 2])
        z = student_vs_teacher(mol)
        hb = parity(ax, z['E_ref'], z['E_pred'])
        ax.set(xlabel=r'$E_\mathrm{PET\text{-}OMol\text{-}L}$ ' + KC, ylabel=r'$E_\mathrm{ML}$ ' + KC)
        L(ax, ('c', 'f')[row])
    save(fig, MAIN + 'fig02_data.pdf')


# ---------------------------------------------------------------------------------------------- S02
def figS02():
    fig, axs = plt.subplots(2, 2, figsize=(7 * 0.85, 6.0), constrained_layout=True)
    for i, mol in enumerate(('dcm', 'aco')):
        z = student_vs_teacher(mol); kind, Fr, Fp = split_forces(z)
        for j, (k, lab) in enumerate(((0, 'monomers'), (1, 'dimers'))):
            ax = axs[i, j]; m = kind == k
            parity(ax, Fr[m].ravel(), Fp[m].ravel(), gs=80, unit='kcal/mol/Å', pct=0.05)
            ax.set(xlabel=r'$F_\mathrm{ref}$ ' + KCA, ylabel=r'$F_\mathrm{ML}$ ' + KCA)
            note(ax, f"{('DCM', 'Acetone')[i]}, {lab}", 'br'); L(ax, 'abcd'[2 * i + j])
    save(fig, SI + 'figS02_force_parity.pdf')


# ---------------------------------------------------------------------------------------------- S03
def figS03():
    fig, axs = plt.subplots(2, 3, figsize=(7, 4.1), constrained_layout=True)
    for i, mol in enumerate(('dcm', 'aco')):
        mae = []
        for ax_ in 'yz':
            z = np.load(AN + f'acodcm_figs/data/scan_{mol}_dimer_{ax_}.npz')
            ref, ml, dmin = z['E_pet_omol_l'], z['E_student'], z['min_intermolecular_distance']
            sel = (ref < 5) & (dmin >= 1.4); mae.append(np.abs(ml - ref)[sel].mean())
            if ax_ == 'y':
                R, th = z['R_com'], z['angle_deg']; Ry, ry, my, dy = R, ref, ml, dmin
                sel_y = sel
        dR = (R[1] - R[0]) / 2; dT = 5
        Rg = np.r_[R - dR, R[-1] + dR]; Tg = np.r_[th - dT, th[-1] + dT]
        for j, (Z, ttl, cm, nm) in enumerate(((ry, 'PET-OMol-L', 'caramel', Normalize(-6, 20)),
                                              (my, 'ML', 'caramel', Normalize(-6, 20)),
                                              (my - ry, 'ML - ref', 'teal_caramel', Normalize(-2, 2)))):
            ax = axs[i, j]
            Zm = np.ma.masked_where(dy.T < 1.4, Z.T)
            pc = ax.pcolormesh(Rg, Tg, Zm, cmap=cm, norm=nm, rasterized=True)
            ax.set_facecolor('0.8')
            ax.set(xlabel=r'$R$ (Å)', ylabel=r'$\theta$ (deg)')
            cb = fig.colorbar(pc, ax=ax, shrink=0.85, pad=0.02, extend='both' if j < 2 else 'both')
            cb.set_label((r'$E_\mathrm{int}$ ' + KC) if j < 2 else r'$\Delta E$ ' + KC, fontsize=6.5)
            L(ax, 'abcdef'[3 * i + j], dx=-0.2)
            if j == 2:
                note(ax, f"MAE ($E_\\mathrm{{ref}}<5$):\n{mae[0]:.2f} (y), {mae[1]:.2f} (z)\nmax |err| {np.abs(my - ry)[sel_y].max():.2f} (y)", 'br', color=K,
                     bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))
            ax.text(0.04, 0.96 if j < 2 else 0.04, ('DCM' if mol == 'dcm' else 'Acetone') if j == 0 else '', transform=ax.transAxes,
                    fontsize=6.5, va='top' if j < 2 else 'bottom', color='w', weight='bold')
    save(fig, SI + 'figS03_rotation_maps.pdf')


# ---------------------------------------------------------------------------------------------- S04
def figS04():
    fig, ax = plt.subplots(figsize=(7 * 0.6, 2.9), constrained_layout=True)
    eps = [1e-3, 1e-4, 1e-5]
    for mol, tag, c in (('dcm', 'dcm36', DCMC), ('aco', 'aco36', ACOC)):
        for prec, ls, mk in (('f32', '-', 'o'), ('f64', '--', 's')):
            d = json.load(open(H + f'results/s1_raw/pbc_{mol}_{tag}_pet_{prec}.json'))['V']['max_abs_impl_minus_fd_atm']
            y = [d[f'eps={e:g}'] for e in eps]
            ax.plot(eps, y, ls=ls, marker=mk, ms=3.5, color=c, label=f"{'DCM' if mol == 'dcm' else 'Acetone'}, float{prec[1:]}")
    ax.set(xscale='log', yscale='log', xlabel='strain step', ylabel=r'max $|\Delta\sigma|$ (atm)')
    ax.invert_xaxis(); ax.legend(frameon=False, loc='upper left')
    note(ax, 'analytic stress vs central finite difference\n(36 Å cell, one frame)', 'br')
    save(fig, SI + 'figS04_stress_fd.pdf')


# ---------------------------------------------------------------------------------------------- S05
def figS05():
    d = json.load(open(H + 'results/s1_raw/viri_forensics_runs.json'))
    ref = {('DCM', 'val_start'): -1392.20, ('ACO', 'val_start'): -1910.56, ('DCM', 'model.crd'): -4287.8}

    def clean(r):
        s = r['start']; k = 'val_start' if s.startswith('val_start') and 'MP2' not in s else ('model.crd' if s.startswith('model.crd') and r['molecule'] == 'DCM' else None)
        return ref.get((r['molecule'], k)) if k else r.get('call1_trace')
    rows = [r for r in d if r.get('call1_trace') is not None]
    fig, ax = plt.subplots(figsize=(7 * 0.7, 3.0), constrained_layout=True)
    for i, r in enumerate(rows):
        c = clean(r); tr = r['call1_trace']; bad = abs(tr - c) > 1.0
        ax.plot([i - 0.35, i + 0.35], [c, c], color=K, lw=0.9, zorder=2)
        ax.plot(i, tr, marker='o' if r['molecule'] == 'DCM' else 's', ms=3.8, mfc=ROLE['flag'] if bad else 'none', mec=ROLE['flag'] if bad else ML, zorder=3, ls='none')
    ax.plot([], [], 'o', mec=ML, mfc='none', label='DCM (open) / acetone (square), within $\\pm$1 kcal/mol')
    ax.plot([], [], 'o', color=ROLE['flag'], label='biased first callback (excluded)')
    ax.plot([], [], color=K, lw=0.9, label='value logged by accepted runs from that start')
    ax.set(xlabel='NpT / NVT start index', ylabel='first-callback strain-virial trace ' + KC)
    ax.set_ylim(-4500, -300); ax.legend(frameon=False, loc='upper left', fontsize=5.6)
    nb = sum(abs(r['call1_trace'] - clean(r)) > 1 for r in rows)
    note(ax, f'{nb} of {len(rows)} starts biased', 'br')
    save(fig, SI + 'figS05_virial_guard.pdf')


# ---------------------------------------------------------------------------------------------- S06
def figS06():
    import acodcm_helpers as m
    fig, ax = plt.subplots(figsize=(7 * 0.6, 2.9), constrained_layout=True)
    res = json.load(open(AN + 'acodcm_store/results/results.json'))['diffusion']
    for mol, nm, c in (('DCM', 'dcm_nvt_long', DCMC), ('ACO', 'aco_nvt_long', ACOC)):
        tj = m.traj(nm); sel = tj['t_ps'] >= 100
        x, box = m.unwrap_com(tj, sel); dt = float(np.median(np.diff(tj['t_ps'][sel])))
        msd = m.msd_fft(x); lag = np.arange(msd.size) * dt
        ax.plot(lag, msd, color=c, label=f"{'DCM' if mol == 'DCM' else 'Acetone'}: $D_\\mathrm{{PBC}}$ = {res[mol]['D_pbc'] * 1e9:.2f}$\\pm${res[mol]['D_pbc_se'] * 1e9:.2f} $\\times10^{{-9}}$ m$^2$ s$^{-1}$")
        segm = [m.msd_fft(x[sg]) for sg in np.array_split(np.arange(x.shape[0]), 3)]   # 3 consecutive segments (as for the SE of D in analyze.py)
        nn = min(len(q) for q in segm); Q = np.array([q[:nn] for q in segm]); lg = np.arange(nn) * dt
        ax.fill_between(lg, Q.mean(0) - Q.std(0, ddof=1) / np.sqrt(3), Q.mean(0) + Q.std(0, ddof=1) / np.sqrt(3), color=c, alpha=0.3, lw=0)
        print('  S06', mol, 'segments', len(segm), 'segment length ps', round(nn * dt, 1), 'band half-width / msd at 100 ps:', round(float((Q.std(0, ddof=1) / np.sqrt(3))[int(100 / dt)] / Q.mean(0)[int(100 / dt)]), 3))
        lo, hi = res[mol]['fit_lag_ps']; f = (lag >= lo) & (lag <= hi)
        ax.plot(lag[f], np.polyval(np.polyfit(lag[f], msd[f], 1), lag[f]), color=K, ls='--', lw=0.7)
    ax.axvspan(20, 200, color='0.93', lw=0, zorder=0)
    ax.set(xlabel='lag (ps)', ylabel=r'centre-of-mass MSD (Å$^2$)', xlim=(0, 400), ylim=(0, None)); ax.legend(frameon=False, loc='upper left')
    note(ax, 'ML/MM NVT, 32 Å, 300 K\nfit 20-200 ps (shaded, dashed)', 'br')
    save(fig, SI + 'figS06_msd.pdf')


# ---------------------------------------------------------------------------------------------- S07
def figS07():
    """g(r) with 5-contiguous-block SE bands; data from analysis/figure_uq_audit/scripts/block_rdf.py (ML/MM: 225 frames 104-1000 ps; CGenFF: 900 frames)."""
    BL = {t: np.load(AN + f'figure_uq_audit/data/rdf_blocks_{t}.npz') for t in ('ml', 'cg')}
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.9), constrained_layout=True)
    def line(ax, mol, key, o=0.0, ls_ml='-', ls_cg='--'):
        for t, c, ls in (('ml', ML, ls_ml), ('cg', MM, ls_cg)):
            r = BL[t][f'{t}_{mol}_r']; g = BL[t][f'{t}_{mol}_{key}_g']; e_ = BL[t][f'{t}_{mol}_{key}_se']
            ax.plot(r, g, color=c, ls=ls); ax.fill_between(r, g - e_, g + e_, color=c, alpha=0.3, lw=0)
    for ri, mol, tit in ((0, 'DCM', 'DCM'), (1, 'ACO', 'Acetone')):
        ax = axs[ri, 0]; line(ax, mol, 'com'); ax.set(xlabel=r'$r_\mathrm{COM}$ (Å)', ylabel='$g(r)$', xlim=(2, 16)); L(ax, 'ad'[ri])
        ax.text(0.96, 0.96, tit, transform=ax.transAxes, ha='right', va='top', fontsize=7, weight='bold')
    for col, keys in ((1, [('C-C', r'C$\cdots$C', (5.9, 1.52, 'left'), '-'), ('Cl-Cl', r'Cl$\cdots$Cl', (3.55, 1.5, 'right'), '-')]), (2, [('H-Cl', r'H$\cdots$Cl', (6.3, 1.17, 'left'), '-')])):
        ax = axs[0, col]
        for k, lab, a1, a2 in keys:
            line(ax, 'DCM', k); ax.text(a1[0], a1[1], lab, fontsize=6, color=K, ha=a1[2], va='center')
        ax.set(xlabel='$r$ (Å)', ylabel='$g(r)$', xlim=(2, 12)); L(ax, 'bc'[col - 1])
    for col, keys in ((1, [('C(O)-C(O)', r'C(=O)$\cdots$C(=O)', '-', '--', (6.4, 1.8, 'left')), ('O-O', r'O$\cdots$O', '-.', (0, (4, 1.5, 1, 1.5)), (6.4, 1.3, 'left'))]), (2, [('O-H(methyl)', r'O$\cdots$H(methyl)', '-', '--', (11.9, 1.12, 'right'))])):
        ax = axs[1, col]
        for k, lab, l1, l2, pos in keys:
            line(ax, 'ACO', k, ls_ml=l1, ls_cg=l2); ax.text(pos[0], pos[1], lab, fontsize=6, ha=pos[2], va='center')
        ax.set(xlabel='$r$ (Å)', ylabel='$g(r)$', xlim=(2, 12)); L(ax, 'ef'[col - 1])
    for ax in axs.flat:
        ax.axhline(1, color='0.75', lw=0.5, zorder=0)
    axs[0, 1].plot([], [], color=ML, label='ML/MM NVT'); axs[0, 1].plot([], [], color=MM, ls='--', label='full CGenFF NVT')
    axs[0, 2].legend(*axs[0, 1].get_legend_handles_labels(), frameon=False, loc='lower right', fontsize=5.8)
    print('  S07 max band half-width over all curves:', {t: round(float(max(BL[t][k].max() for k in BL[t].files if k.endswith('_se'))), 3) for t in BL})
    save(fig, SI + 'figS07_site_rdfs.pdf')


# ---------------------------------------------------------------------------------------------- S08
def figS08():
    import acodcm_exp_ir as e
    z = np.load(H + 'results/s2_ir_spectra.npz')
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.8), constrained_layout=True, sharex=True)
    lo, hi = 500, 3200
    def get(k, dip):
        wn, I = z[f'{k}|{dip}|wn'], z[f'{k}|{dip}|I']; m = (wn >= lo) & (wn <= hi); I = I[m]; return wn[m], I / np.nanmax(I)
    sets = {'dcm': dict(liq='dcm_mlmm_liquid', gas='dcm_mlmm_gas_jax_T300', cg='dcm_cgenff_liquid', ex='DCM'),
            'aco': dict(liq='aco_mlmm_liquid_T300', gas='aco_mlmm_gas_jax_T300', cg='aco_cgenff_liquid', ex='ACO')}
    for ax, (mol, d), lab in zip(axs, sets.items(), 'ab'):
        for key, dip, c, ls, nm in ((d['liq'], 'fixed CGenFF charges', ML, '-', 'ML/MM liquid, fixed charges'),
                                    (d['liq'], 'E3x one-body', LRN, '-.', 'ML/MM liquid, learned dipoles'),
                                    (d['gas'], 'fixed CGenFF charges', ROLE['mlmm_gas'], ':', 'ML/MM gas, fixed charges'),
                                    (d['cg'], 'fixed CGenFF charges', MM, '--', 'full CGenFF liquid')):
            try:
                x, y = get(key, dip); ax.plot(x, y, color=c, ls=ls, lw=0.7, label=nm)
            except KeyError:
                print('missing', key, dip)
        ex = e.load_exp(d['ex'], 'liquid')
        if ex is not None:
            wn, A = ex[0], ex[1]; m = (wn >= lo) & (wn <= hi); ax.plot(wn[m], A[m] / np.nanmax(A[m]), color=K, lw=0.7, label='experiment (NIST, liquid)')
        ax.set(ylabel='normalised intensity', xlim=(lo, hi)); L(ax, lab, dx=-0.06)
        ax.text(0.99, 0.95, 'DCM' if mol == 'dcm' else 'Acetone', transform=ax.transAxes, ha='right', va='top', weight='bold', fontsize=7)
    h, l_ = axs[0].get_legend_handles_labels(); fig.legend(h, l_, loc='outside upper center', ncol=5, frameon=False, fontsize=5.8)
    axs[1].set_xlabel(r'$\tilde\nu$ (cm$^{-1}$)')
    save(fig, SI + 'figS08_ir_full.pdf')


# ---------------------------------------------------------------------------------------------- S09
def figS09():
    z = np.load(H + 'figs/s2/fig_s2_window_data.npz', allow_pickle=True)
    fig, axs = plt.subplots(1, 2, figsize=(7 * 0.9, 2.7), constrained_layout=True)
    spec = [('ACO|C=O stretch', 'acetone C=O'), ('DCM|C-Cl asym. stretch', r'DCM C$-$Cl asym.')]
    for ax, (pre, ttl), l in zip(axs, spec, 'ab'):
        for lab, c, mk in (('ML/MM, fixed CGenFF charges (JAX gas, liquid T)', ML, 'o'), ('ML/MM, E3x one-body (JAX gas, liquid T)', LRN, 's'),
                           ('full CGenFF, fixed CGenFF charges (CHARMM gas)', MM, '^')):
            k = f'{pre}|{lab}'
            if k in z.files:
                a = z[k]; ax.plot(a[0], a[1], marker=mk, ms=3.5, color=c, ls='-', label=lab.split(' (')[0].replace('ML/MM, ', 'ML/MM ').replace('fixed CGenFF charges', 'fixed charges').replace('E3x one-body', 'learned dipole'))
        if pre.startswith('ACO'):
            ax.axhline(-19.0, color=K, lw=0.7, ls=':'); ax.text(0.5, -18.0, 'experiment $-$19.0', fontsize=5.8, ha='left', va='bottom')
        ax.axhline(0, color='0.75', lw=0.5, zorder=0)
        ax.set(xscale='log', xlabel='correlation window (ps)', ylabel=r'$\Delta\tilde\nu$ gas$\to$liquid (cm$$^{-1}$$)'.replace('$$', '') if False else r'$\Delta\tilde\nu$ (cm$^{-1}$)')
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())   # sparse minor labels (3x10^0, 4x10^0) overlapped
        ax.text(0.04, 0.96, ttl, transform=ax.transAxes, va='top', fontsize=7, weight='bold'); L(ax, l)
    h, l_ = axs[1].get_legend_handles_labels(); fig.legend(h, l_, loc='outside lower center', ncol=3, frameon=False, fontsize=5.8)
    save(fig, SI + 'figS09_ir_window.pdf')


# ---------------------------------------------------------------------------------------------- S10
def figS10():
    R = H + 'results/s7/'; T = MR + 'training/acodcm_mp2/results/'
    fig, axs = plt.subplots(1, 2, figsize=(7 * 0.85, 2.9), constrained_layout=True, sharey=False)
    for ax, mol, nm, l in zip(axs, ('dcm', 'aco'), ('DCM', 'Acetone'), 'ab'):
        tf = [T + f'curves_{mol}_mp2_transfer.npz'] + [R + f'curves_{mol}_mp2_transfer_seed{s}.npz' for s in (1, 2)]
        sc = [T + f'curves_{mol}_mp2_scratch.npz'] + [R + f'curves_{mol}_mp2_scratch_seed{s}.npz' for s in (1, 2)]
        for fs, c, lab in ((tf, ML, 'transfer from PET-OMol-L weights'), (sc, ROLE['lam'], 'random start')):
            for j, f in enumerate(fs):
                d = np.load(f); ax.plot(d['epoch'], d['valid_energy_mae'], color=c, lw=0.8, alpha=0.9 if j == 0 else 0.45, label=lab if j == 0 else None)
        pv = np.load(T + f'preds_{mol}_student_valid.npz'); mae = np.abs(pv['E_pred'] - pv['E_ref']).mean()
        ax.axhline(mae, color=K, ls=':', lw=0.9, label='PET-OMol-L-trained model'); ax.text(395, mae * 1.05, f'{mae:.2f}', fontsize=6, ha='right', va='bottom')
        ax.set(xlabel='epoch', ylabel=r'validation energy MAE ' + KC, yscale='log', xlim=(0, 400)); L(ax, l)
        ax.text(0.04, 0.04, nm, transform=ax.transAxes, fontsize=7, weight='bold')
    axs[0].legend(frameon=False, loc='upper right', fontsize=5.8)
    save(fig, SI + 'figS10_mp2_transfer.pdf')


# ---------------------------------------------------------------------------------------------- S11
def figS11():
    d = json.load(open(H + 'results/s11_hole_tl.json'))
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.7), constrained_layout=True)
    p = d['dcm_path']; hh = np.array(p['hh'])
    ax = axs[0]
    ax.plot(hh, p['transfer'], color=ROLE['ink2'], ls='--', label='before (MP2 transfer)')
    ax.plot(hh, p['hole_transfer_o1c150_lr5e-4'], color=ML, label='after (+ hole labels)')
    ax.plot(hh, p['mp2'], 'o', mfc='none', mec=K, ms=3, label='RI-MP2/def2-TZVP')
    ax.set(xlabel=r'd(H$-$H) (Å)', ylabel=r'$E-E(1.8\,\mathrm{Å})$ ' + KC); ax.invert_xaxis(); ax.legend(frameon=False, loc='upper left', fontsize=5.8); L(ax, 'a')
    ax.set_title('DCM H$_2$ elimination', loc='right', fontsize=6.5)
    # (b) rigid COM approach path 7 of training/intermolecular_holes (closest pair H...Cl at every point); before = production
    #     PET-distilled student, after = contact-repaired student (c15ft, 939 contact dimers); symbols = PET-OMol-L teacher on the same geometries
    import csv
    P = list(csv.DictReader(open(DATA + 'figdata/si_cost_defects/dcm_HCl_contact_path.csv')))
    P = [r for k, r in enumerate(P) if k == 0 or r['dmin_A'] != P[k - 1]['dmin_A']]   # the stored path repeats the 2.00 A point once
    dm = np.array([float(r['dmin_A']) for r in P]); col = lambda k: np.array([float(r[k]) for r in P])
    ax = axs[1]
    ax.plot(dm, col('U_production_kcal'), color=ROLE['ink2'], ls='--', label='before (production)')
    ax.plot(dm, col('U_repaired_c15ft_kcal'), color=ML, label='after (+ contacts)')
    ax.plot(dm, col('U_teacher_PET_OMol_L_kcal'), 'o', mfc='none', mec=K, ms=3, label='PET-OMol-L')
    ax.axhline(0, color='0.6', lw=0.5)
    cap = 15 * 23.0605; ax.axhline(cap, color='0.55', lw=0.6, ls=':')   # repair-set cap: path points with teacher U <= 15 eV were training labels
    ax.text(3.15, cap + 15, 'repair-set cap (15 eV)', fontsize=5.5, color='0.4', ha='left', va='bottom')
    ax.set(xlabel=r'd(H$\cdots$Cl) (Å)', ylabel=r'$E_\mathrm{int}$ ' + KC, xlim=(3.25, 0.85), ylim=(-120, 1280)); L(ax, 'b')
    ax.legend(frameon=False, loc='upper left', fontsize=5.8)
    ax.set_title(r'DCM H$\cdots$Cl contact', loc='right', fontsize=6.5)
    print('  S11b production min %.1f kcal/mol at %.2f A' % (col('U_production_kcal').min(), dm[col('U_production_kcal').argmin()]))
    a = d['aco_paths']['ch_pet']; t = np.array(a['target'])
    ax = axs[2]
    ax.plot(t, a['transfer'], color=ROLE['ink2'], ls='--'); ax.plot(t, a['hole_transfer_o1c300_lr5e-4'], color=ML); ax.plot(t, a['mp2'], 'o', mfc='none', mec=K, ms=3)
    ax.set(xlabel=r'd(C$-$H) (Å)', ylabel=r'$E-E_\mathrm{min}$ ' + KC); ax.set_title('acetone C$-$H stretch', loc='right', fontsize=6.5); L(ax, 'c')
    save(fig, SI + 'figS11_defects.pdf')


# ---------------------------------------------------------------------------------------------- S01 / S12
MMK = {9: 'o', 10.5: 'D', 11: 's', 12.5: '^', 13: 'v'}    # MM endpoint -> marker (same in both panels of S01)


def figS01():
    """Cutoff grid (SI Table si:tab:cutoffgrid), data/figdata/si_cost_defects/cutoff_grid.csv (extract/si_cost_defects/build_figdata.py).
    (a) CHARMM+MLpot NVE MD-loop throughput (RTX 5090, 36 A boxes, 0.5 fs; mean of 3 reps, bars SD over reps) vs outer ML switch radius,
    one series per MM endpoint. (b) |E(rh)-E(rh=8)|/N at the same MM endpoint, 20 NpT frames, mean +- SE over frames."""
    import csv
    from matplotlib.lines import Line2D
    rows = list(csv.DictReader(open(DATA + 'figdata/si_cost_defects/cutoff_grid.csv')))
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.7), constrained_layout=True)
    nmol = {}
    for mol, nm, c in (('dcm', 'DCM', DCMC), ('aco', 'Acetone', ACOC)):
        R = [r for r in rows if r['mol'] == mol]; nmol[mol] = int(R[0]['n_mol'])
        mms = sorted({float(r['mm_end_A']) for r in R})
        for k, mm in enumerate(mms):
            S = sorted((r for r in R if float(r['mm_end_A']) == mm), key=lambda r: float(r['rh_A']))
            rh = np.array([float(r['rh_A']) for r in S]); dx = (k - (len(mms) - 1) / 2) * 0.06
            ms, sd = np.array([float(r['ms_step_mean']) for r in S]), np.array([float(r['ms_step_sd']) for r in S])
            nsd = 43.2 / ms; nsd_e = nsd * sd / ms                       # ns/day at 0.5 fs = 43.2 / (ms per step)
            mk = MMK[mm]
            axs[0].errorbar(rh + dx, nsd, yerr=nsd_e, color=c, marker=mk, ms=4.2, mfc=c, mec='white', mew=0.3, capsize=1.5, lw=0.6)
            de, se = np.array([float(r['dE_per_N_kcal']) for r in S]), np.array([float(r['dE_per_N_se_kcal']) for r in S])
            m = rh < 8
            axs[1].errorbar(rh[m] + dx, de[m], yerr=se[m], color=c, marker=mk, ms=4.2, mfc=c, mec='white', mew=0.3, capsize=1.5, lw=0.6)
            axs[1].plot([8 + dx], [0], ls='none', marker=mk, ms=4.0, mfc='white', mec=c, mew=0.7)
            for r in S:
                print(f"  S01 {nm} rh={r['rh_A']} mm={r['mm_end_A']}: {r['ms_step_mean']} ms/step, {43.2 / float(r['ms_step_mean']):.3f} ns/day, "
                      f"|dE|/N={r['dE_per_N_kcal']} +- {r['dE_per_N_se_kcal']}")
    ax = axs[0]
    ax.set(xlabel=r'outer ML switch radius $r_\mathrm{h}$ (Å)', ylabel=r'MD-loop speed (ns day$^{-1}$)', xlim=(5.6, 8.4), ylim=(0, 1.3)); ax.set_xticks([6, 7, 8])
    hm = [Line2D([], [], color=c, marker='o', ms=4.2, mec='white', mew=0.3, lw=0.6, label=f'{nm} ($N={nmol[mol]}$)') for mol, nm, c in (('dcm', 'DCM', DCMC), ('aco', 'Acetone', ACOC))]
    ax.legend(handles=hm, frameon=False, fontsize=5.8, loc='upper right'); L(ax, 'a')
    ax = axs[1]
    hk = [Line2D([], [], color='0.35', marker=MMK[mm], ms=4.2, mfc='0.35', mec='0.35', mew=0.3, ls='none', label=f'{mm:g} Å') for mm in sorted(MMK)]
    hk.append(Line2D([], [], color='0.35', marker='o', ms=4.0, mfc='white', mec='0.35', mew=0.7, ls='none', label='reference (8 Å)'))
    ax.legend(handles=hk, title='MM endpoint', title_fontsize=5.8, frameon=False, fontsize=5.8, loc='upper right', ncol=1)
    ax.set(xlabel=r'outer ML switch radius $r_\mathrm{h}$ (Å)', ylabel=r'$|E(r_\mathrm{h})-E(8\,\mathrm{Å})|/N$ ' + KC, xlim=(5.6, 8.4), ylim=(-0.04, 1.0)); ax.set_xticks([6, 7, 8]); L(ax, 'b')
    save(fig, SI + 'figS01_cost_cutoff.pdf')


def figS12():
    """Many-body energy per molecule of 20-mer liquid clusters; data/builder: analysis/figure_uq_audit/scripts/build_manybody.py"""
    import csv
    rows = list(csv.DictReader(open(AN + 'figure_uq_audit/data/manybody_clusters.csv')))
    fig, ax = plt.subplots(figsize=(7 * 0.6, 2.8), constrained_layout=True)
    rng = np.random.default_rng(1)
    for xi, (mol, c) in enumerate((('DCM', DCMC), ('acetone', ACOC))):
        for src, mk in (('ML/MM NVT', 'o'), ('PET-MAD box', '^')):
            v = np.array([float(r['Emb_per_mol_kcal']) for r in rows if r['mol'] == mol and r['source'] == src])
            if len(v):
                ax.plot(xi + rng.uniform(-0.18, 0.18, len(v)), v, mk, color=c, ms=3, mfc='none' if mk == '^' else c, mew=0.7, alpha=0.8,
                        label=f'{src} ($n={len(v)}$)' if xi == 0 else None)
        v = np.array([float(r['Emb_per_mol_kcal']) for r in rows if r['mol'] == mol])
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar([xi + 0.34], [m], yerr=[se], fmt='s', color='k', ms=3.5, capsize=2.5, lw=1.0, label='mean $\\pm$ SE (all clusters)' if xi == 0 else None)
        ax.text(xi + 0.34, m + se + 0.01, f'{m:.3f}$\\pm${se:.3f}', fontsize=5.8, ha='center', va='bottom')
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['DCM', 'acetone']); ax.set_xlim(-0.5, 1.6); ax.set_ylim(-0.08, 0.22)
    ax.set_ylabel(r'$(E_\mathrm{total}-E_\mathrm{2\text{-}body})/n$ ' + KC)
    ax.legend(frameon=False, loc='upper right', fontsize=5.8)
    save(fig, SI + 'figS12_manybody.pdf')


# ---------------------------------------------------------------------------------------------- fig03 engines
def fig03():
    EP = AN + 'engine_parity/'
    fig, axs = plt.subplots(2, 2, figsize=(7, 4.9), constrained_layout=True)
    ax = axs[0, 0]
    ev = 23.060548
    for mol, mk in (('dcm', 'DCM'), ('aco', 'Acetone')):
        a = np.load(EP + f'data/sp_{mol}_f32_charmm_callback.npz'); b = np.load(EP + f'data/sp_{mol}_f32_jaxmd_ase.npz')
        Fc, Fj = a['F_charmm'].ravel() * ev, b['F_jaxmd'].ravel() * ev
        ax.plot(Fc[::3], Fj[::3], '.', ms=1.2, color=DCMC if mol == 'dcm' else ACOC, alpha=0.4, rasterized=True, label=f'{mk} (float32 JAX-MD)', zorder=2 if mol == 'dcm' else 1)
        print(mol, 'F f32 MAE,RMSE,max', np.abs(Fc - Fj).mean(), np.sqrt(((Fc - Fj) ** 2).mean()), np.abs(Fc - Fj).max())
        if mol == 'dcm': mm = (np.abs(Fc - Fj).mean(), np.sqrt(((Fc - Fj) ** 2).mean()), np.abs(Fc - Fj).max())
        else: ma = (np.abs(Fc - Fj).mean(), np.sqrt(((Fc - Fj) ** 2).mean()), np.abs(Fc - Fj).max())
        b64 = np.load(EP + f'data/sp_{mol}_f64_jaxmd_ase.npz'); a64 = np.load(EP + f'data/sp_{mol}_f64_charmm_callback.npz')
        d64 = np.abs(a64['F_charmm'] - b64['F_jaxmd']).max() * ev
        if mol == 'dcm': m64 = d64
        else: a64m = d64
    lim = (-150, 150); ax.plot(lim, lim, color=K, lw=0.4); ax.set(xlim=lim, ylim=lim, aspect='equal', xlabel=r'$F_\mathrm{PyCHARMM}$ ' + KCA, ylabel=r'$F_\mathrm{JAX\text{-}MD}$ ' + KCA)
    e1 = lambda v: f'{v:.1e}'.replace('e-0', 'e-')
    ax.text(0.98, 0.03, f'DCM, acetone\nfloat32 MAE: {mm[0]:.3f}, {ma[0]:.3f}\nfloat32 max: {mm[2]:.2f}, {ma[2]:.2f}\nfloat64 max: {e1(m64)}, {e1(a64m)}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=5.6, multialignment='left')
    ax.legend(frameon=False, loc='upper left', markerscale=4); L(ax, 'a')
    # (b) pressure: JAX-MD vs CHARMM configurational pressure error (SI table of the manuscript; per-frame data not stored)
    ax = axs[0, 1]
    sysn = ['Acetone\n379/36 Å', 'DCM\n439/36 Å', 'Acetone\n266/32 Å']
    rms = {'float64': [2, 1, 3], 'float32, fd': [1354, 824, 205], 'float32, fd64': [2, 2, 2]}
    mx = {'float64': [4, 2, 5], 'float32, fd': [2096, 1255, 356], 'float32, fd64': [3, 3, 5]}
    x = np.arange(3)
    for j, (k, c) in enumerate((('float64', ROLE['jaxmd_f64']), ('float32, fd', ROLE['jaxmd']), ('float32, fd64', ROLE['jaxmd_fd64']))):
        ax.bar(x + (j - 1) * 0.26, rms[k], 0.24, color=c, label=k); ax.plot(x + (j - 1) * 0.26, mx[k], 'v', color=K, ms=3, ls='none', label='maximum' if j == 0 else None)
    ax.set(yscale='log', ylabel='JAX-MD $-$ CHARMM\n' + r'$|\Delta P_\mathrm{conf}|$ RMS (atm)'); ax.set_xticks(x, sysn, fontsize=6)
    ax.set_ylim(0.5, 3e4); ax.legend(frameon=False, fontsize=5.8, loc='upper center', ncol=2); L(ax, 'b'); ax.set_title('20 identical frames (SI table values)', fontsize=6.5, loc='left')
    # (c) NVE
    ax = axs[1, 0]
    th = np.load(AN + 'acodcm_store/thermo/dcm_nve_long.npz'); t = th['t_ps']; E = th['Etot']; N = 308
    m = t > 10; y = (E[m] - E[m][0]) / N; tt = t[m]; C = ROLE['charmm']
    import figstyle as _fs
    ax.plot(tt, y, color=C, lw=_fs.REP_LW, alpha=_fs.REP_ALPHA, label='PyCHARMM, 1 ns production NVE (one run)')
    # one run, no repeats: bold mean and light +-1 SD of the fluctuation within log-spaced bins (not a between-run spread)
    be = np.geomspace(tt[0], tt[-1], 41); ib = np.digitize(tt, be) - 1
    bm = np.array([[tt[ib == k].mean(), y[ib == k].mean(), y[ib == k].std()] for k in range(40) if np.sum(ib == k) > 3])
    ax.fill_between(bm[:, 0], bm[:, 1] - bm[:, 2], bm[:, 1] + bm[:, 2], color=C, alpha=_fs.SD_ALPHA, lw=0, label=r'bin mean $\pm$1 SD within bin')
    ax.plot(bm[:, 0], bm[:, 1], color=C, lw=1.3)
    ax.set(xscale='log', xlabel='t (ps)', ylabel=r'$\Delta E_\mathrm{tot}$ per molecule ' + KC); ax.legend(frameon=False, loc='upper left', fontsize=5.8)
    ax.set_title('DCM, 0.5 fs', loc='right', fontsize=6.5); L(ax, 'c')   # JAX-MD 64-bit NVE replicas: figS14 (si:fig:cons a) and si:tab:conserv64
    # (d) speed: like-for-like rows of SI Table si:tab:engine (same revision f67e18c5d, 32 A boxes, RTX 5090, 0.5 fs),
    #     data/figdata/si_cost_defects/engine_speed.csv (extract/si_cost_defects/build_figdata.py)
    import csv
    ES = {(r['mol'], r['row']): float(r['ns_day']) for r in csv.DictReader(open(DATA + 'figdata/si_cost_defects/engine_speed.csv'))}
    ax = axs[1, 1]
    bars = [('CHARMM+MLpot, NVE, float32 network + float64 state', 'CHARMM/MLpot NVE', ROLE['charmm'], None),
            ('JAX-MD, NVE, float32 network + float64 state', 'JAX-MD NVE (float32 + x64 state)', ROLE['jaxmd'], None),
            ('JAX-MD, NVE, float64', 'JAX-MD NVE float64', ROLE['jaxmd_f64'], None),
            ('JAX-MD, NVT, float32', 'JAX-MD NVT float32', ROLE['jaxmd'], '////')]
    for i, (mol, nm) in enumerate((('dcm', 'DCM'), ('aco', 'Acetone'))):
        for j, (row, lab, c, ht) in enumerate(bars):
            val = ES[(mol, row)]
            ax.bar(i * 5 + j, val, 0.8, color=c, hatch=ht, edgecolor='white' if ht else None, lw=0, label=lab if i == 0 else None)
            ax.text(i * 5 + j, val + 0.05, f'{val:.2f}', ha='center', fontsize=5.8)
    ax.set_xticks([1.5, 6.5], ['DCM (1,540 atoms)', 'Acetone (2,660 atoms)']); ax.set_ylabel(r'MD-loop speed (ns day$^{-1}$)'); ax.set_ylim(0, 5.0)
    ax.legend(frameon=False, fontsize=5.8, loc='upper center', ncol=2); L(ax, 'd')
    save(fig, MAIN + 'fig03_engines.pdf')


ALL = dict(fig02=fig02, S01=figS01, S02=figS02, S03=figS03, S04=figS04, S05=figS05, S06=figS06, S07=figS07, S08=figS08, S09=figS09,
           S10=figS10, S11=figS11, S12=figS12, fig03=fig03)
if __name__ == '__main__':
    want = sys.argv[1:] or list(ALL)
    for k in want:
        try:
            ALL[k]()
        except Exception:
            print('FAILED', k); traceback.print_exc()
