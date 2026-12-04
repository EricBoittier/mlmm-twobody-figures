"""Provenance only (NOT run by reproduce_all.py): cut the inputs of data-supplement Fig. D6 (centre-of-mass MSD, NVT ML/MM, DCM and acetone) into data/figdata/v1_figD6_msd/.
Final RI-MP2 models only.  Protocols copied from the values dirs (the macros vDCMdiff, vACOdiff must be reproduced):
  DCM  (dcm_v1_values_2026-12-04/scripts/thermo_diff.py): F07_dcm308 nvt009-014, 600 ps, 0.1 ps frames, atoms made whole by MIC to atom 0, mass-weighted COM, unwrapped
       with the frame-to-frame MIC rule, system-COM drift removed; fit 20-200 ps lag on the full MSD, SE over 2 segments of 300 ps (SI protocol, 4 Dec); Yeh-Hummer eta 0.4058 mPa s, L 32 A.
  ACO  (aco_v1_values_2026-12-04/scripts/s02_structure_D.py): F08_aco266 nvt001-009, 900 ps, 1 ps spacing (every 10th frame), no drift removal; fit window 20-200 ps lag
       on the full MSD; SE over 3 segments of 300 ps; Yeh-Hummer +eta 0.2987 mPa s (interpolated to 300 K).
Files: msd.csv (mol,lag_ps,msd_full,msd_w1..w3 [Angstrom^2], 0.5 ps rows for DCM, 1 ps for ACO, up to the window length), fits.csv (per mol: fit window, per-window and
full D_pbc, YH, D_inf, SE, band), checks.csv.  Side value: DCM over 20-200 ps (the window of the SI text) is also written to fits.csv."""
import csv, glob, json, os
from pathlib import Path
import numpy as np, h5py
REPO = Path(__file__).resolve().parents[2]; ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs"))); AN = ROOT / "analysis"
RUNS = AN / "mp2_dataset_2026-12-02/recreate/runs"; OUT = REPO / "data/figdata/v1_figD6_msd"; OUT.mkdir(parents=True, exist_ok=True)
L = 32.0; kB = 1.380649e-23; T = 300.0


def msd_fft(x):
    """mean over particles of <|x(t+k)-x(t)|^2>, x (n, N, 3), FFT (thermo_diff.py / s02 identical algebra)"""
    n, N = x.shape[0], x.shape[1]
    f = np.fft.rfft(x, 2 * n, axis=0); ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].sum((1, 2))
    sq = (x ** 2).sum((1, 2)); cs = np.concatenate([[0], np.cumsum(sq)])
    S1 = np.array([(cs[n] - cs[k] + cs[n - k]) for k in range(n)])
    return (S1 - 2 * ac) / (n - np.arange(n)) / N


def slope(lag, m, lo, hi):
    w = (lag >= lo) & (lag <= hi); c = np.polyfit(lag[w], m[w], 1); return c[0] / 6 * 10.0, c   # A^2/ps -> 1e-9 m^2/s


# ---------------- DCM
MASS = np.array([12.0107, 1.00794, 1.00794, 35.453, 35.453]); X = []
for i in range(9, 15):
    with h5py.File(glob.glob(str(RUNS / f'dcm_final_s2/F07_dcm308/nvt{i:03d}/*_nvt.h5'))[0], 'r') as f: P = f['positions'][:].astype(np.float64).reshape(-1, 308, 5, 3)
    d = P - P[:, :, :1]; d -= L * np.round(d / L); W = P[:, :, :1] + d; X.append((W * MASS[None, None, :, None]).sum(2) / MASS.sum())
X = np.concatenate(X); d = np.diff(X, axis=0); d -= L * np.round(d / L); U = np.concatenate([X[:1], X[:1] + np.cumsum(d, 0)]); U -= U.mean(1, keepdims=True)
dt = 0.1; n = len(U); print('DCM frames', n)
eta = 0.4058e-3; YH = 2.837297 * kB * T / (6 * np.pi * eta * L * 1e-10) * 1e9
mf = msd_fft(U); lag = np.arange(n) * dt; NW = 2; win = [msd_fft(U[i * n // NW:(i + 1) * n // NW]) for i in range(NW)]; lagw = np.arange(len(win[0])) * dt   # 2 x 300 ps segments (SI protocol, as acetone); lagw = np.arange(len(win[0])) * dt
fit = {}
def Dwin(m, lg, lo, hi): return slope(lg, m, lo, min(hi, lg[-1] / 3))
Df = slope(lag, mf, 20, 200); Dw = [slope(lagw, w, 20, 200) for w in win]   # SI protocol: 20-200 ps lag on the full MSD
fit['DCM'] = dict(fit_lo=20, fit_hi=200, D_pbc_full=Df[0], D_pbc_w=[x[0] for x in Dw], YH=YH, D_inf_full=Df[0] + YH, D_inf_w=[x[0] + YH for x in Dw], seg_ps=300, c_full=Df[1])
fit['DCM']['D_pbc_w'] += [float('nan')] * (3 - NW)
fit['DCM']['D_inf_mean_w'] = float(np.mean(fit['DCM']['D_inf_w'])); fit['DCM']['D_inf_se'] = float(np.std(fit['DCM']['D_inf_w'], ddof=1) / np.sqrt(NW))
D2 = Dwin(mf, lag, 20, 200); D2w = [Dwin(w, lagw, 20, 200)[0] for w in win]
side = dict(D_inf_full_20_200=D2[0] + YH, D_inf_mean_w_20_200=float(np.mean(D2w) + YH), D_inf_se_w_20_200=float(np.std(D2w, ddof=1) / np.sqrt(3)))
k = np.arange(0, len(lagw), 5); rows = [['DCM', f'{lagw[i]:.2f}', repr(float(mf[i])), *[repr(float(w[i])) for w in win]] for i in k] ; rows = [r + ['nan'] * (6 - len(r)) for r in rows]
# ---------------- ACO
C = []
Z = np.array([8, 6, 6, 6, 1, 1, 1, 1, 1, 1]); ma = np.array([{8: 15.9994, 6: 12.011, 1: 1.008}[z] for z in Z])
for s in sorted(glob.glob(str(RUNS / 'aco_final_s0/F08_aco266/nvt0[0-9][0-9]')))[1:]:
    with h5py.File(glob.glob(s + '/*_nvt.h5')[0], 'r') as f: P = f['positions'][:].astype(float).reshape(-1, 266, 10, 3)
    d = P - P[:, :, :1]; d -= L * np.round(d / L); W = P[:, :, :1] + d; C.append((W * ma[None, None, :, None]).sum(2) / ma.sum())
C = np.concatenate(C)[::10]; d = np.diff(C, axis=0); d -= L * np.round(d / L); UA = np.concatenate([C[:1], C[:1] + np.cumsum(d, 0)])
eta = (0.3027 + (300 - 298.15) / (303.15 - 298.15) * (0.2918 - 0.3027)) * 1e-3; YHa = 2.837297 * kB * T / (6 * np.pi * eta * L * 1e-10) * 1e9
nA = len(UA); mfa = msd_fft(UA); lagA = np.arange(nA) * 1.0; wina = [msd_fft(UA[i * 300:(i + 1) * 300]) for i in range(3)]; lagwa = np.arange(300) * 1.0
Dfa = slope(lagA, mfa, 20, 200); Dwa = [slope(lagwa, w, 20, 200) for w in wina]
fit['ACO'] = dict(fit_lo=20, fit_hi=200, D_pbc_full=Dfa[0], D_pbc_w=[x[0] for x in Dwa], YH=YHa, D_inf_full=Dfa[0] + YHa, D_inf_w=[x[0] + YHa for x in Dwa], seg_ps=300, c_full=Dfa[1])
fit['ACO']['D_inf_mean_w'] = float(np.mean(fit['ACO']['D_inf_w'])); fit['ACO']['D_inf_se'] = float(np.std(fit['ACO']['D_inf_w'], ddof=1) / np.sqrt(3))
rows += [['ACO', f'{lagwa[i]:.2f}', repr(float(mfa[i])), *[repr(float(w[i])) for w in wina]] for i in range(300)]
with open(OUT / 'msd.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['mol', 'lag_ps', 'msd_full', 'msd_w1', 'msd_w2', 'msd_w3']); w.writerows(rows)
with open(OUT / 'fits.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['mol', 'fit_lo_ps', 'fit_hi_ps', 'seg_ps', 'slope_full', 'icpt_full', 'D_pbc_full', 'D_pbc_w1', 'D_pbc_w2', 'D_pbc_w3', 'YH', 'D_inf_full', 'D_inf_se_windows', 'D_inf_mean_windows'])
    for m, v in fit.items(): w.writerow([m, v['fit_lo'], v['fit_hi'], v['seg_ps'], *[repr(float(x)) for x in v['c_full']], repr(float(v['D_pbc_full'])), *[repr(float(x)) for x in v['D_pbc_w']], repr(float(v['YH'])), repr(float(v['D_inf_full'])), repr(float(v['D_inf_se'])), repr(float(v['D_inf_mean_w']))])
with open(OUT / 'side_values.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['key', 'value']); [w.writerow([k, repr(v)]) for k, v in side.items()]
V = json.load(open(AN / 'dcm_v1_values_2026-12-04/out/thermo_diff.json'))['diffusion_1e-9_m2_s']['from_nvt009']; VA = json.load(open(AN / 'aco_v1_values_2026-12-04/out/structure_D.json'))['D']
CHK = [['dcm_D_inf_full (3.2998)', V['Dinf_all'], fit['DCM']['D_inf_full']], ['dcm_D_inf_mean_win200 (3.3026; vDCMdiff 3.30)', V['Dinf_win200']['mean'], fit['DCM']['D_inf_mean_w']],
       ['dcm_D_inf_se_win200 (0.112; vDCMdiff 0.11)', V['Dinf_win200']['se'], fit['DCM']['D_inf_se']], ['dcm_YH', V['YH'], YH],
       ['aco_D_inf_full (vACOdiff 4.18)', VA['D_inf'], fit['ACO']['D_inf_full']], ['aco_D_inf_se_3x300 (vACOdiff 0.04)', VA['D_inf_se'], fit['ACO']['D_inf_se']], ['aco_YH', VA['YH'], YHa]]
CHK += [['SIDE dcm D_inf 20-200 ps full 600 ps', '', side['D_inf_full_20_200']], ['SIDE dcm D_inf 20-200 ps, mean of 3 windows', '', side['D_inf_mean_w_20_200']]]
with open(OUT / 'checks.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['quantity', 'value_dir', 'computed']); w.writerows(CHK)
for c in CHK: print(c)
print(side)
