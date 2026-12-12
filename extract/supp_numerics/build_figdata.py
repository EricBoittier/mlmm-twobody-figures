"""Extract the data behind the numerical-validation supplement (stress, engine parity, NVE) from the raw analysis tree.
Usage: MLMM_H=<metatomic-runs dir> python extract/supp_numerics/build_figdata.py   (short CPU job; writes data/figdata/supp_numerics/)."""
import os, json, csv
import numpy as np, h5py
H = os.environ['MLMM_H']; OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'figdata', 'supp_numerics')
os.makedirs(OUT, exist_ok=True)
K = 23.060547830619026
def w(name, rows, hdr):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        c = csv.writer(f); c.writerow(hdr); c.writerows(rows)

# 1. stress vs finite differences (final checkpoints, manuscript 36 A frames)
R = H + '/analysis/analysis_small_results_2026-12-06/data/analysis_small_results_login12_20261206_1623/results/'
rows = []
for mol in ('dcm', 'aco'):
    for prec in ('f32', 'f64'):
        j = json.load(open(f'{R}pbc_{mol}_L36_{prec}/pbc_{mol}_state_final_L36_{prec}.json'))
        for k, v in j['V']['max_abs_impl_minus_fd_atm'].items():
            rows.append([mol, 'float' + prec[1:], float(k.split('=')[1]), v, j['meta']['ckpt_sha256'][:12], j['meta']['n_mol'], round(j['meta']['L'], 4)])
w('stress_fd.csv', rows, ['liquid', 'ml_precision', 'strain_step', 'max_abs_dsigma_atm', 'ckpt_sha12', 'n_mol', 'cell_A'])

# 2. engine parity: per-component |dF| exceedance, pressure per frame, statistics
D = H + '/analysis/pend_fill_2026-12-06/cheap/engine_parity/data/'
variants = [('f64', 'JAX-MD float64'), ('f32xhi', 'JAX-MD float32 network, highest matmul precision'), ('f32x', 'JAX-MD float32 network, default (TF32)')]
thr = np.logspace(-8, 1, 91)
rows = []; prow = []; srow = []
for mol, n in (('dcm', 308), ('aco', 266)):
    ch = np.load(D + f'sp_{mol}_f64_charmm_callback.npz'); Fc = ch['F_charmm'] * K; Ec = ch['E_charmm']
    C = ch['P_charmm_prsi_prsi2_atomic_strain_vire_viri']; Pch = C[:, 5] * 68568.4 / 32.0 ** 3
    ref = np.load(D + f'sp_{mol}_f64_jaxmd_ase.npz'); Pref = ref['P_jaxmd_fdrundtype_h1e-3__fd64_h1e-5__fd64_h1e-3_atm'][:, 1]
    for tag, nm in variants:
        x = np.load(D + f'sp_{mol}_{tag}_jaxmd_ase.npz'); dF = np.abs(x['F_jaxmd'] * K - Fc).ravel()
        dE = np.abs(x['E_jaxmd'] - Ec) * K / n
        for t in thr: rows.append([mol, tag, t, float((dF > t).mean())])
        srow.append([mol, tag, nm, len(Ec), dF.mean(), np.sqrt((dF ** 2).mean()), dF.max(), dE.mean(), dE.max()])
        P = x['P_jaxmd_fdrundtype_h1e-3__fd64_h1e-5__fd64_h1e-3_atm']
        # columns: float-run FD h=1e-3, fd64 (float64 inputs) h=1e-5, fd64 h=1e-3
        cols = {'f64': [('fd64, h=1e-5', 1)], 'f32xhi': [('fd', 0), ('fd64', 1)], 'f32x': [('fd', 0), ('fd64', 1)]}[tag]
        for cn, ci in cols:
            d = P[:, ci] - Pch
            for i, v in enumerate(d): prow.append([mol, tag, cn, i, v])
w('engine_dF_exceedance.csv', rows, ['liquid', 'jaxmd_variant', 'threshold_kcal_mol_A', 'fraction_components_above'])
w('engine_vs_charmm_stats.csv', srow, ['liquid', 'jaxmd_variant', 'description', 'n_frames', 'dF_mae_kcal_mol_A', 'dF_rms_kcal_mol_A', 'dF_max_kcal_mol_A', 'dE_per_molecule_mean_kcal_mol', 'dE_per_molecule_max_kcal_mol'])
w('engine_dP_per_frame.csv', prow, ['liquid', 'jaxmd_variant', 'pressure_variant', 'frame', 'dP_jaxmd_minus_charmm_viri_atm'])
st = json.load(open(H + '/analysis/pend_fill_2026-12-06/cheap/out/engine_parity_final_stats.json'))
json.dump({k: {kk: st[k][kk] for kk in ('n_frames', 'F_rms_ref_kcal', 'charmm_vs_jaxmd_f64', 'f32x_vs_f32xhi', 'P_charmmVIRI_minus_jaxf64fd', 'P_range_atm', 'P_f64_h1e-3_minus_h1e-5') if kk in st[k]} for k in ('dcm', 'aco')} | {'aco_gas': st['aco_gas']['charmm_vs_jaxmd_f64'], 'aco_gas_f32_vs_f64': st['aco_gas'].get('f32_vs_f64')},
          open(os.path.join(OUT, 'engine_parity_final_stats_excerpt.json'), 'w'), indent=1)

# 3. NVE statistics: recompute short 64-bit replicas with the method of nve_v1_values_2026-12-04/nve_analysis.py
B = H + '/analysis/mp2_dataset_2026-12-02/recreate/runs/'
EV = 23.060548
def mbb(tt, yy, nb, rng, nrs=1000):
    starts = np.arange(0, len(tt) - nb); sl = []
    for _ in range(nrs):
        idx = np.concatenate([np.arange(s, s + nb) for s in rng.choice(starts, int(np.ceil(len(tt) / nb)))])[:len(tt)]
        sl.append(np.polyfit(tt[idx], yy[idx], 1)[0])
    return np.std(sl, ddof=1)
short = {f'DCM_F{20+i}': (B + f'dcm_final_s2/F{20+i}_dcm308/nve001/pbc_nve_jaxmd_nve.h5', 308) for i in range(4)}
nve = []
for tag, (p, N) in short.items():
    f = h5py.File(p); t, E, Kn = [np.array(f[k]) for k in ('time_ps', 'total_energy', 'kinetic_energy')]
    dt = np.median(np.diff(t)); y = (E - E[0]) * EV / N; m = t >= t[0] + 0.1 * (t[-1] - t[0])
    tt, yy = t[m] / 1e3, y[m]; pf = np.polyfit(tt, yy, 1); se = mbb(tt, yy, int(round(4.0 / dt)), np.random.default_rng(1))
    res = E - np.polyval(np.polyfit(t, E, 1), t)
    nve.append([tag, 'DCM', 'float64', 'JAX-MD', float(t[-1]), N, pf[0] * 1e4, se * 1e4, pf[0] * N, se * N, np.std(res) * EV / N * 1e3, np.std(res) / np.std(Kn), 'fit t>=%.0f ps, 4 ps blocks' % t[m][0]])
res_json = json.load(open(H + '/analysis/nve_v1_values_2026-12-04/nve_results.json'))
names = {'DCM_F16_fp32': ('DCM_F16', 'DCM', 'float32', 308), 'DCM_F19_fp64': ('DCM_F19', 'DCM', 'float64', 308), 'ACO_F17_fp32': ('ACO_F17', 'acetone', 'float32', 266),
         'ACO_F24_fp64_40ps': ('ACO_F24', 'acetone', 'float64', 266),
         'ACO_F25_fp64_40ps': ('ACO_F25', 'acetone', 'float64', 266), 'ACO_F26_fp64_40ps': ('ACO_F26', 'acetone', 'float64', 266)}
for k, (tag, mol, prec, N) in names.items():
    d = res_json[k]; blk = d['block_ps']
    nve.append([tag, mol, prec, 'JAX-MD', d['t_end_ps'], N, d['slope_kcal_mol_per_mol_ns'] * 1e4, d['se'] * 1e4, d['box_kcal_mol_ns'], d['box_se'], d['sd_Etot_kcal_mol_per_mol'] * 1e3, d['ratio_sdEtot_sdEkin'], f"fit t>={d['fit_from_ps']:.0f} ps, {blk:.0f} ps blocks"])
f18c = json.load(open(H + '/analysis/nve_v1_values_2026-12-04/F18c_update_results.json'))
d = f18c['F18_F18c_t>=50ps_full1005']   # F18 (0-375 ps) continued by F18c (375-1005 ps)
nve.append(['ACO_F18', 'acetone', 'float64', 'JAX-MD', d['t_end_ps'], 266, d['slope_per_mol'] * 1e4, d['se'] * 1e4, d['box'], d['box_se'], d['sd_Etot_1e3'], d['ratio_sdEtot_sdEkin'], 'fit t>=50 ps, 45 ps blocks'])
rep = json.load(open(H + '/analysis/tbd_fill_2026-12-11/f64rep/f64rep_results.json'))
for i in range(7):
    d = rep[f'r{i:02d}']
    nve.append([f'ACO_rep{i}', 'acetone', 'float64', 'JAX-MD', d['t_end'], 266, d['slope_per_mol'] * 1e4, d['se'] * 1e4, d['box'], d['box_se'], d['sd_Etot_1e3'], d['ratio'], 'fit t>=50 ps, 45 ps blocks'])
w('nve_summary.csv', nve, ['run', 'liquid', 'ml_precision', 'engine', 'length_ps', 'n_mol', 'slope_1e-4_kcal_mol_ns_per_mol', 'se_1e-4', 'slope_box_kcal_mol_ns', 'se_box', 'sd_etot_1e-3_kcal_mol_per_mol', 'ratio_sd_etot_sd_ekin', 'fit'])
tr = np.load(H + '/analysis/tbd_fill_2026-12-11/f64rep/f64rep_traces.npz')
w('nve_aco_f64_replicas_traces.csv', [[i, float(t), float(y)] for i in range(7) for t, y in zip(tr[f'r0{i}_t'], tr[f'r0{i}_y'])], ['replica', 't_ps', 'dE_per_mol_kcal'])
print('done', len(nve))
