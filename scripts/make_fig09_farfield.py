"""Far-field panel(s) for fig09: rms ESP error vs distance r from the centre of mass on QM radial shells (no vdW-shell confound).
Data: data/analysis/dcmnet_rescore/data/esp_points_farfield.npz (QM/model ESP on radial shells; produced on the cluster).
Import farfield_panel(ax, P, ...) into make_figs_pbc_charges_ir.py, or run standalone for a preview:  python3 make_fig09_farfield.py [npz]"""
import sys, os
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
DATA = str(REPO / 'data') + '/'; OUTD = str(REPO / 'out') + '/'
os.makedirs(OUTD, exist_ok=True)
import sys, numpy as np, matplotlib
from esp_boot import binned_rms_boot
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import ROLE, apply_palette
apply_palette()
ML, MM, HY, REL, FT4 = ROLE['mlmm'], ROLE['q_fixed'], ROLE['q_ft3'], ROLE['q_released'], ROLE['q_ft4']
NPZ = DATA + 'analysis/dcmnet_rescore/data/esp_points_farfield.npz'
STYLE = {'fixed': ('CGenFF fixed', MM, '-'), 'released_n3': ('released n=3', REL, '--'), 'n3_cgenff': ('fine-tuned n=3', HY, '-'), 'n4_qm': ('fine-tuned n=4', FT4, '-')}


def rms_by_r(P, key, rmin_atom=1.2):
    ok = P['d_atom'] >= rmin_atom; r = P['r_com']; rs = np.unique(np.round(r, 3))
    err = P[key] - P['V_qm'] if key != 'V_qm' else P['V_qm']
    return rs, np.array([np.sqrt(np.mean(err[ok & (np.abs(r - x) < 1e-3)] ** 2)) for x in rs])


def rms_by_r_boot(P, key, rmin_atom=1.2):
    """as rms_by_r plus 95% conformer-bootstrap band (resampling the 120 conformers); returns rs, est, lo, hi, replicates"""
    r = P['r_com']; rs, bi = np.unique(np.round(r, 3), return_inverse=True)
    err = P[key] - P['V_qm'] if key != 'V_qm' else P['V_qm']
    est, lo, hi, rep = binned_rms_boot(P['conf'], bi, err, len(rs), mask=P['d_atom'] >= rmin_atom)
    return rs, est, lo, hi, rep


def farfield_panel(ax, P=None, show_guides=True):
    P = P if P is not None else np.load(NPZ, allow_pickle=False)
    models = [('V_fixed', 'fixed')] + [(f'V_{m}', m) for m in P['models']]
    slopes = {}
    ax.axvspan(4.5, 6.0, color='0.88', lw=0); ax.text(5.25, 0.97, 'ML/MM\nswitch', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=5.8, color='0.35')
    ax.axvline(10.5, color='0.4', lw=0.7, ls=':'); ax.text(10.45, 0.97, 'MM cutoff', transform=ax.get_xaxis_transform(), ha='right', va='top', fontsize=5.8, color='0.35', rotation=90)
    r, y = rms_by_r(P, 'V_qm'); ax.plot(r, y, color='k', lw=1.1, ls=(0, (3, 1.5)), label='QM ESP (rms)')
    r, y = rms_by_r(P, 'V_dip_qm'); ax.plot(r, rms_by_r(P, 'V_qm')[1] * 0 + np.array([np.sqrt(np.mean(((P['V_qm'] - P['V_dip_qm'])[(P['d_atom'] >= 1.2) & (np.abs(P['r_com'] - x) < 1e-3)]) ** 2)) for x in r]), color='0.45', lw=0.9, ls=(0, (1, 1.5)), label='QM minus point dipole')
    for key, m in models:
        nm, c, ls_ = STYLE.get(m, (m, ROLE['jaxmd'], '-')); r, y, lo, hi, rep = rms_by_r_boot(P, key)
        ax.plot(r, y, color=c, ls=ls_, lw=1.1, marker='o', ms=2.4, label=nm); ax.fill_between(r, lo, hi, color=c, alpha=0.25, lw=0)
        ok = r >= 4.5; slopes[nm] = np.polyfit(np.log(r[ok]), np.log(y[ok]), 1)[0]
        sb = np.array([np.polyfit(np.log(r[ok]), np.log(q[ok]), 1)[0] for q in rep]); slopes[nm + ' [95% CI]'] = tuple(np.percentile(sb, [2.5, 97.5]))
    if show_guides:
        x = np.array([6.0, 11.0]); r0, y0 = rms_by_r(P, 'V_fixed'); yref = y0[np.argmin(abs(r0 - 6.0))] * 0.55
        ax.plot(x, yref * (x / 6.0) ** -2, color='0.55', lw=0.7); ax.text(10.9, yref * (11 / 6.0) ** -2 * 1.12, r'$\propto r^{-2}$', fontsize=6, ha='right', va='bottom', color='0.4')
        ax.plot(x, yref * 3 * (x / 6.0) ** -1, color='0.55', lw=0.7); ax.text(10.9, yref * 3 * (11 / 6.0) ** -1 * 1.12, r'$\propto r^{-1}$', fontsize=6, ha='right', va='bottom', color='0.4')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(2.8, 12.5)
    ax.set_xticks([3, 4, 6, 8, 11]); ax.set_xticklabels(['3', '4', '6', '8', '11']); ax.minorticks_off()
    ax.set_xlabel('distance from molecular centre $r$ (Å)'); ax.set_ylabel(r'rms ESP (kcal mol$^{-1}$ e$^{-1}$)')
    return slopes


if __name__ == '__main__':
    P = np.load(sys.argv[1] if len(sys.argv) > 1 else NPZ, allow_pickle=False)
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    s = farfield_panel(ax, P); ax.legend(frameon=False, fontsize=5.8, loc='lower left')
    print('log-log slopes (r >= 4.5 A):', {k: (np.round(v, 2) if np.ndim(v) else round(v, 2)) for k, v in s.items()})
    fig.savefig(OUTD + 'fig09_farfield_preview.png', dpi=170)
