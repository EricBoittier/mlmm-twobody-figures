"""SI figures S01-S12 (+ fig02_data, fig03_engines) written to out/. Run:  python scripts/make_figs_si.py [fig02 S01 ... S12 fig03]
Style: mmml 'nature' preset, autumn-caramel Okabe semantic colours from figstyle.ROLE (ML/MM burnt caramel, CGenFF deep teal, reference black).
DUMMY watermark only on panels that truly lack data (S11 panel b, not in the manuscript).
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


ALL = dict(fig02=fig02, S01=figS01, S02=figS02, S03=figS03, S04=figS04, S05=figS05, S06=figS06, S07=figS07, S08=figS08, S09=figS09,
           S10=figS10, S11=figS11, S12=figS12, fig03=fig03)
if __name__ == '__main__':
    want = sys.argv[1:] or list(ALL)
    for k in want:
        try:
            ALL[k]()
        except Exception:
            print('FAILED', k); traceback.print_exc()
