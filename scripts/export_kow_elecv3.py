"""Export the 5-frame K_ow analysis (analyse_kow_elecv3.py, elec segment v3 = 13 states and v2 = 5 states, same code) to
data/figdata/mwo_kow_lj/ CSVs used by make_fig07_simple.py (Fig. 8) and make_fig06_water_methanol_octanol.py (Fig. 7 a,e).
    python3 scripts/export_kow_elecv3.py
"""
import csv, json, shutil, os
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent
SRC = REPO / 'data/training/octanol/freeenergy/mlmm_chain/ft3sol_100'
FD = REPO / 'data/figdata/mwo_kow_lj'
KT = 1.337
# v3x = v3 chains with the weak windows extended 100 -> 400 ps (elec k02-k08, S1 k00-k05; analyse_kow_elecv3.py --ext ext22nov)
R = {v: json.load(open(SRC / f'kow_results_elecv3_{f}.json')) for v, f in (('v3', 'v3'), ('v2', 'v2'), ('v3x', 'v3_ext22nov'))}
FR = sorted(set(R['v3']['frames_complete']) & set(R['v2']['frames_complete']) & set(R['v3x']['frames_complete']), key=int)
LABEL = {'v2': 'v2', 'v3': 'v3', 'v3x': 'v3ext'}

# ---- per chain
rows = []
for v in ('v2', 'v3', 'v3x'):
    for f in FR:
        for leg in ('water', 'wetoct'):
            for d in ('fwd', 'rev'):
                c = R[v]['per_frame'][str(f)]['chains'][f'{leg}_{d}']
                rows.append(dict(elec=LABEL[v], frame=f, box=leg, direction=d, dG_MBAR=c['dG_MBAR'], dG_MBAR_err=c['err_MBAR'],
                                 dG_BAR=c['dG_BAR'], dG_BAR_err=c['err_BAR'], dF_S1=c['S1']['BAR'], dF_elec=c['elec']['BAR'],
                                 dF_vdW=c['vdW']['BAR'], n_elec_states=c['n_elec_states']))
fn = FD / 'kowlj_ab_chains_elecv3_v2v3.csv'
with open(fn, 'w') as fh:
    fh.write('# columns: elec (v3 = 13-state lambda_elec schedule in wet octanol; v3ext = the same chains with wet-octanol elec windows k02-k08 and S1 windows k00-k05 extended from 100 to 400 ps, 24 Nov; v2 = 5-state, same analysis code), frame, box '
             '(water|wetoct), direction, dG_MBAR, dG_MBAR_err, dG_BAR, dG_BAR_err (kcal/mol), dF_S1, dF_elec, dF_vdW (adjacent-BAR '
             'segment sums; dG = -(S1+elec+vdW)), n_elec_states. Water leg and wet-octanol S1/vdW are the v2 chains in both rows. '
             'T = 292.15 K. Source: <home>/training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_elecv3_{v3,v2,v3_ext22nov}.json '
             '(analyse_kow_elecv3.py --frames 0-4 [--elec v2] [--ext ext22nov])\n')
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('wrote', fn, len(rows))

# ---- log Kow summary (rows looked up by method)
fn = FD / 'kowlj_c_logKow.csv'
old = [l for l in open(fn)]
if not (FD / 'kowlj_c_logKow.csv.bak_22Nov').exists(): shutil.copy(fn, FD / 'kowlj_c_logKow.csv.bak_22Nov')
had_tot = any(l.startswith('method,') and l.rstrip('\n').endswith(',err_tot') for l in old)
cg = [l if had_tot else l.rstrip('\n') + ',\n' for l in old if l.startswith('CGenFF') or l.startswith('experiment')]
out = []
for v, lab in (('v3x', 'ML/MM/MM elec v3 + ext (5 frames)'), ('v3', 'ML/MM/MM elec v3 (5 frames)'), ('v2', 'ML/MM/MM elec v2 (5 frames)')):
    P = R[v]['per_frame']; lk = np.array([P[str(f)]['logKow_MBAR'] for f in FR]); lb = np.array([P[str(f)]['logKow_BAR'] for f in FR])
    hy = np.mean([P[str(f)]['logKow_err_hyst_MBAR'] for f in FR])
    fo = [(P[str(f)]['chains']['water_fwd']['dG_MBAR'] - P[str(f)]['chains']['wetoct_fwd']['dG_MBAR']) / KT for f in FR]
    ro = [(P[str(f)]['chains']['water_rev']['dG_MBAR'] - P[str(f)]['chains']['wetoct_rev']['dG_MBAR']) / KT for f in FR]
    note = (f'MBAR fwd/rev mean per frame, mean over frames {FR}; per frame ' + ' '.join(f'{x:.2f}' for x in lk)
            + f'; BAR {lb.mean():.3f}; fwd-only {np.mean(fo):.3f}; rev-only {np.mean(ro):.3f}')
    se = lk.std(ddof=1) / np.sqrt(len(lk))
    # uncertainty quoted in the paper: SE over frames and mean half fwd/rev hysteresis added in quadrature
    out.append(f'"{lab}",{lk.mean()},{se},{hy},"{note}",{np.hypot(se, hy)}\n')
with open(fn, 'w') as fh:
    fh.write('# columns: method, logKow, err_stat (ML/MM/MM: SE over frames; classical: SE over replicas), err_hyst (mean over '
             'frames of per-frame sqrt(h_w^2 + h_o^2)/(2.303RT), h = half fwd-rev hysteresis of each leg; ML/MM only), notes, '
             'err_tot (ML/MM/MM: sqrt(err_stat^2 + err_hyst^2), the uncertainty quoted in the paper). Sources: mlmm_chain/ft3sol_100/kow_results_elecv3_{v3,v2,v3_ext22nov}.json; '
             'classical/kow_results.json (both under <home>/training/octanol/freeenergy/). Frame-0-only value of 17 Nov '
             '(-1.071 +- 0.171 +- 0.574) in kowlj_c_logKow.csv.bak_22Nov.\n')
    fh.write('method,logKow,err_stat,err_hyst,notes,err_tot\n'); fh.writelines(out + cg)
print('wrote', fn)

# ---- v3 elec schedule (wet octanol)
fn = FD / 'mwo_a_schedule_elecv3_wetoct.csv'
E3 = [1, .95, .9, .85, .8, .75, .7, .6, .5, .375, .25, .125, 0]
with open(fn, 'w') as fh:
    fh.write('# columns: v3_index, lambda_elec, v2_equiv_index (5 + 4*(1-lambda_elec); v2 elec states 5-9 are linear in index). '
             'Wet-octanol elec segment of the K_ow chains (MMML_ALCH_SCHEDULE=v3elec, ~/mmml-perf/mmml/md/alchemy.py S2_ELEC_V3), '
             'lambda_ML = 0, lambda_vdW = 1; v3 state 0 = v2 state 5, state 12 = v2 state 9.\n')
    fh.write('v3_index,lambda_elec,v2_equiv_index\n')
    for k, e in enumerate(E3): fh.write(f'{k},{e},{5 + 4 * (1 - e)}\n')
print('wrote', fn)

# ---- wet-octanol windows extended from 100 to 400 ps (24 Nov): S1 = v2 states 0-5, elec = v3 states 2-8 (lambda_elec 0.9 ... 0.5)
fn = FD / 'mwo_a_kow_extended_windows.csv'
S1 = [(k, k, 1.0 - 0.2 * k, 1.0) for k in range(6)]
with open(fn, 'w') as fh:
    fh.write('# columns: segment (S1 = v2 states 0-5, lambda_ML 1 -> 0; elec = v3 states 2-8 of mwo_a_schedule_elecv3_wetoct.csv), state_index '
             '(v2 index for S1, v3 index for elec), v2_equiv_index (position on the v2 state axis), lambda_ml, lambda_elec, length_ps (100 -> 400 ps, no replica '
             'exchange; frames 0-4, forward and reverse chains of the wet-octanol leg; analyse_kow_elecv3.py --ext ext22nov)\n')
    fh.write('segment,state_index,v2_equiv_index,lambda_ml,lambda_elec,length_ps\n')
    for k, i, lm, le in S1: fh.write(f'S1,{k},{i},{lm:.1f},{le},400\n')
    for k in range(2, 9): fh.write(f'elec,{k},{5 + 4 * (1 - E3[k])},0.0,{E3[k]},400\n')
print('wrote', fn)
