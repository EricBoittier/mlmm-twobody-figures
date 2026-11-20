# MLMM_ROOT = root of the original (cluster-side) directory tree that holds analysis/, handoff/ and student_md/; provenance only, not run by reproduce_all.py
"""Step 5: assemble the small data bundle that the reproducer figure script reads (data/figdata/ir_redesign/ in mlmm-twobody-figures)."""
import json, shutil, numpy as np
from pathlib import Path
A = Path(__import__('os').environ['MLMM_ROOT']) / 'analysis'; D = Path(__file__).resolve().parents[1]/'data'; OUT = D/'bundle'; OUT.mkdir(exist_ok=True)
for f in ('ir_full_spectra.npz', 'ordering_frames_mlmm.npz', 'ordering_frames_cgenff.npz', 'coupling_mlmm.npz', 'coupling_cgenff.npz', 'localk_energy_table.csv'):
    shutil.copy(D/f, OUT/f)
R = A/'ir300_replicas_2026-11-18/results'
u = json.load(open(R/'uncertainty_table.json')); rep = json.load(open(R/'ir300_replicas.json'))
b = {k: u[k] for k in ('n_gas', 'gas_peak_mean', 'gas_peak_sd', 'gas_T_slope', 'gas_T_slope_se', 'T_vib_mean', 'T_vib_sd', 'gas_peak_at_Tliq', 'gas_peak_at_Tliq_se', 'shift_Tmatched', 'shift_pooled_raw',
                                 'shift_orig_pair', 'numerical_sd_all_variants', 'numerical_range', 'liquid_sd_two_way', 'calibration_MD_over_local', 'epistemic_family_calibrated', 'epistemic_family_local',
                                 'teacher_direct_env_uncal', 'sampling_se_pooled', 'shift_local_se')}
b['teacher_cluster'] = {k: u['teacher_cluster'][k] for k in ('teacher_minus_student', 'tms_se', 'n', 'shift_student_mean', 'shift_teacher_mean')}
b['gas_peaks_bond_coordinate'] = {k: {kk: v[kk] for kk in ('peak', 'T_vib', 'boot_sd', 'seed') if kk in v} for k, v in rep['gas'].items()}
b['gas_peaks_bond_coordinate']['f64_s21'] = {kk: rep['gas_f64']['f64'][kk] for kk in ('peak', 'T_vib') if kk in rep['gas_f64']['f64']}
b['liquid_peak_bond_coordinate'] = rep['pooled']['nu_liq']; b['T_liq'] = rep['pooled']['T_liq']
# ML/MM + CGenFF shifts of tab:ir (v0.tex) and Delta H_vap (tab:aco, si:tab:cgenff, si:tab:ljscan)
b['tab_ir'] = {'ML/MM': {'peak': [-19.1, 2.2], 'centroid': [-20.6, 1.1], 'bond coordinate': [-19.95, 0.353], 'learned dipole': [-20.1, 2.3]},
               'CGenFF': {'peak': [4.57, 1.54], 'centroid': [2.05, 0.21], 'bond coordinate': [1.37, 0.108], 'learned dipole': [3.64, 1.58]}, 'experiment': {'peak': [-19.0, None]}}
b['dhvap_kcal'] = {'ML/MM': [7.567, 0.017], 'CGenFF': [7.416, 0.014], 'experiment': [7.462, None], 'ML/MM_lambda_eps_0.821_300K_ljscan_basis': [7.412, 0.024], 'ML/MM_stock_300K_ljscan_basis': [7.832, 0.024],
                   'CGenFF_NpT': [7.213, 0.019], 'note': 'ML/MM and CGenFF: tab:aco / si:tab:cgenff (fixed experimental density, ideal-gas reference); lambda_eps rows: si:tab:ljscan (stored-frame refit, as-simulated volume)'}
json.dump(b, open(OUT/'ir_budget.json', 'w'), indent=1, default=float)
print(sorted(p.name for p in OUT.iterdir()), [type(v).__name__ for v in list(rep['gas'].values())[:1]], list(rep['gas']['s11'].items())[:6])
