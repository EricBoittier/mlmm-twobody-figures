"""Step 1: full IR spectra (0-4000 cm-1) for the hero figure, from STORED data only.
 * liquid/gas ML/MM and CGenFF curves: handoff s2_ir_spectra.npz (fixed-CGenFF-charge dipole, w^2 C_cl, tau 2 ps Hann, zp 8; see scripts/s2/ir_shifts.py)
 * 10 gas replicas (analysis/ir300_replicas_2026-11-18/results/gas + the original seed 7): same estimator re-applied to the stored positions
   (fixed CGenFF charges, 5 blocks, tau 2 ps, harmonic lineshape); gate: reproduce the stored seed-7 curve.
Output: data/ir_full_spectra.npz (small).  Usage: python3 s1_ir_spectra.py"""
import sys, json, numpy as np
from pathlib import Path
R = Path('/mmhome/boittier/home/metatomic-runs'); H = R/'handoff/pbc_mlmm_2026-09-26'
sys.path.insert(0, str(H/'scripts/s2'))
import importlib.util
spec_ = importlib.util.spec_from_file_location('irs', H/'scripts/s2/ir_shifts.py'); irs = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(irs)
OUT = Path(__file__).resolve().parents[1]/'data'
S = np.load(H/'results/s2_ir_spectra.npz')
DT = 0.002; NLAG = 1000; Q = irs.CHG['ACO']
def gas_spec(path):
    d = np.load(path, allow_pickle=True); pos = d['pos']
    mu = (pos.astype(np.float64)*Q[None, None, :, None]).sum(2)          # (nt,32,3)
    c = irs.block_acfs(mu, NLAG, 5).mean(0)
    return irs.spec(c, DT, 300.0, 'harmonic')
out = {}
keys = {'mlmm_liquid': 'aco_mlmm_liquid_T300', 'mlmm_gas': 'aco_mlmm_gas_jax_T300', 'cgenff_liquid': 'aco_cgenff_liquid', 'cgenff_gas': 'aco_cgenff_gas32'}
sel = None
for k, v in keys.items():
    wn = S[f'{v}|fixed CGenFF charges|wn']; I = S[f'{v}|fixed CGenFF charges|I']
    m = wn <= 4200; out[f'{k}_wn'] = wn[m]; out[f'{k}_I'] = I[m]
# gate: seed 7
wn, I = gas_spec(H/'data/s2_gas/aco_pet_gas_T300.npz')
w0 = S['aco_mlmm_gas_jax_T300|fixed CGenFF charges|wn']; I0 = S['aco_mlmm_gas_jax_T300|fixed CGenFF charges|I']
w = (wn > 1700) & (wn < 1900); w2 = (w0 > 1700) & (w0 < 1900)
print('gate seed7: recomputed peak', wn[w][np.argmax(I[w])], 'stored peak', w0[w2][np.argmax(I0[w2])], 'max |dI|/I0max in window', np.abs(np.interp(w0[w2], wn, I)-I0[w2]).max()/I0[w2].max(), flush=True)
reps = {'orig_s7': H/'data/s2_gas/aco_pet_gas_T300.npz'}
G = R/'analysis/ir300_replicas_2026-11-18/results/gas'
for s in (11, 12, 13, 14, 15, 16, 17, 18): reps[f's{s}'] = G/f'aco_pet_gas_T300_s{s}.npz'
rep_I = []; names = []
for n, p in reps.items():
    wn, I = gas_spec(p); m = wn <= 4200; rep_I.append(np.interp(out['mlmm_gas_wn'], wn[m], I[m])); names.append(n); print(n, 'peak', wn[(wn>1700)&(wn<1900)][np.argmax(I[(wn>1700)&(wn<1900)])], flush=True)
out['rep_I'] = np.array(rep_I); out['rep_names'] = np.array(names); out['rep_wn'] = out['mlmm_gas_wn']
np.savez_compressed(OUT/'ir_full_spectra.npz', **out)
