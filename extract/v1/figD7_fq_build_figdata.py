"""Provenance only (NOT run by reproduce_all.py): cut the inputs of data-supplement Fig. D7 (total structure factors F(Q)=S(Q)-1 of liquid DCM, NVT, vs experiment) into data/figdata/v1_figD7_fq/.
ML/MM: final RI-MP2 model, F07_dcm308 nvt009-014 (dcm_v1_values_2026-12-04 out/seg g(r) + intramolecular distances; Lorch R=15.5 A; CD2Cl2 neutron weights, Waasmaier-Kirfel X-ray;
       sq() copied from dcm_v1_values_2026-12-04/scripts/derive_struct.py).  Pooled curve = out/sq_F07.npz; the six 100 ps blocks are recomputed with the same sq().
CGenFF: data/figdata/fq_overlay (v0, model-independent).  Experiment: data/expt_rdf/dcm_fq_{neutron,xray}.csv (Pothoczki 2010 Fig. 1, digitised).
Files: fq_mlmm.csv (Q, neutron, xray, neutron_b1..b6, xray_b1..b6; Q 0.3-16), fq_cgenff.csv, fq_expt_{neutron,xray}.csv, stats.csv, checks.csv."""
import csv, json, os, shutil
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs"))); AN = ROOT / "analysis"
DV = AN / "dcm_v1_values_2026-12-04"; OUT = REPO / "data/figdata/v1_figD7_fq"; OUT.mkdir(parents=True, exist_ok=True)
DR, RH = 0.02, 15.5
EDGES = np.arange(0, RH + DR / 2, DR); RC = 0.5 * (EDGES[1:] + EDGES[:-1])
PAIRS = [('C', 'C'), ('C', 'Cl'), ('Cl', 'Cl'), ('C', 'H'), ('Cl', 'H'), ('H', 'H')]
Q = np.arange(0.3, 20.0 + 1e-9, 0.02); B = {'H': -3.739, 'D': 6.671, 'C': 6.646, 'Cl': 9.577}
WK = json.load(open(AN / 'dcm_partial_rdf/wk_coeffs_H_C_Cl.json'))
fx = lambda el, q: WK[el]['c'] + sum(a * np.exp(-b * (q / (4 * np.pi)) ** 2) for a, b in zip(WK[el]['a'], WK[el]['b']))
NPM = {'C': 1, 'H': 2, 'Cl': 2}
pool = lambda z, k: np.mean([x[k] for x in z], 0)
def sq(zs, nmol=308):
    V = float(np.mean([z['V'] for z in zs])); N = 5 * nmol; c = {s: NPM[s] * nmol / N for s in NPM}; rho_o = {s: NPM[s] * (nmol - 1) / V for s in NPM}
    lorch = np.sinc(RC / RH); kern = 4 * np.pi * RC ** 2 * lorch * np.sinc(np.outer(Q, RC) / np.pi) * DR
    I = {(a, b): kern @ (pool(zs, f'g_{a}-{b}') - 1) for a, b in PAIRS}
    Dd = {}
    for a, b in PAIRS:
        rij = np.concatenate([z[f'intra_{a}-{b}'] for z in zs]); nfr = sum(int(z['nintra']) for z in zs)
        Dd[(a, b)] = np.sinc(np.outer(Q, rij) / np.pi).sum(1) / nfr / N
    out = {}
    for wn, w in {'neutron': {'C': B['C'], 'Cl': B['Cl'], 'H': B['D']}, 'xray': {s: fx(s, Q) for s in NPM}}.items():
        Fi = 0; Fa = 0
        for a, b in PAIRS:
            mult = 1.0 if a == b else 2.0
            Fi = Fi + mult * c[a] * w[a] * w[b] * rho_o[b] * I[(a, b)]; Fa = Fa + 2.0 * w[a] * w[b] * Dd[(a, b)]
        norm = sum(c[s] * w[s] for s in NPM) ** 2; out[wn] = (Fi + Fa) / norm
    return out
zs = [np.load(DV / f'out/seg/F07_dcm308_nvt{i:03d}.npz') for i in range(9, 15)]
pooled = np.load(DV / 'out/sq_F07.npz'); blocks = [sq([z]) for z in zs]
chk = max(np.abs(pooled['neutron'] - sq(zs)['neutron']).max(), np.abs(pooled['xray'] - sq(zs)['xray']).max()); print('pooled recompute vs sq_F07.npz max diff', chk)
m = Q <= 16.0
hdr = ['Q_invA', 'neutron', 'xray'] + [f'neutron_b{i + 1}' for i in range(6)] + [f'xray_b{i + 1}' for i in range(6)]
with open(OUT / 'fq_mlmm.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(hdr)
    for i in np.where(m)[0]: w.writerow([f'{Q[i]:.3f}', repr(float(pooled['neutron'][i])), repr(float(pooled['xray'][i]))] + [repr(float(b['neutron'][i])) for b in blocks] + [repr(float(b['xray'][i])) for b in blocks])
for p in ('neutron', 'xray'): shutil.copy(REPO / f'data/expt_rdf/dcm_fq_{p}.csv', OUT / f'fq_expt_{p}.csv')
tags = {'neutron': 'neutronCD2Cl2_0.3-10', 'xray': 'xray_0.3-16'}
with open(OUT / 'fq_cgenff.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Q_invA', 'neutron', 'xray'])
    d = {p: np.genfromtxt(REPO / f'data/figdata/fq_overlay/cgenff_nvt_SQ_{tags[p]}.csv', delimiter=',', names=True) for p in tags}
    for p in tags: assert d[p]['Q_invA'].size
    for q, v in zip(d['xray']['Q_invA'], d['xray']['S_total_minus1']): w.writerow([f'{q:.3f}', repr(float(np.interp(q, d['neutron']['Q_invA'], d['neutron']['S_total_minus1'], right=np.nan))), repr(float(v))])
# stats (compare_fq.py conventions)
exp = {p: np.loadtxt(REPO / f'data/expt_rdf/dcm_fq_{p}.csv', delimiter=',', comments='#', skiprows=5) for p in tags}
def pk(Q_, F, lo, hi):
    mm = (Q_ >= lo) & (Q_ <= hi); i = np.where(mm)[0][np.argmax(F[mm])]; s = slice(max(i - 3, 0), i + 4); c = np.polyfit(Q_[s], F[s], 2); q = -c[1] / (2 * c[0]); return q, np.polyval(c, q)
cg = {p: (d[p]['Q_invA'], d[p]['S_total_minus1']) for p in tags}; ml = {p: (Q, pooled[p]) for p in tags}
rows = []
for p, (lo, hi, rl) in {'neutron': (1.2, 1.9, (0.7, 9.0)), 'xray': (1.3, 2.0, (0.8, 14.0))}.items():
    Qe, Fe = exp[p].T; q, h = pk(Qe, Fe, lo, hi); rows.append([p, 'expt', q, h, ''])
    for nm, dd in (('mlmm', ml), ('cgenff', cg)):
        q, h = pk(*dd[p], lo, hi); mm = (Qe >= rl[0]) & (Qe <= rl[1]); rms = float(np.sqrt(np.mean((np.interp(Qe[mm], *dd[p]) - Fe[mm]) ** 2))); rows.append([p, nm, q, h, rms])
    rb = []
    for b in blocks: q, h = pk(Q, b[p], lo, hi); rb.append((q, h))
    rows.append([p, 'mlmm_blocks_mean_se_peakQ_peakF', np.mean([x[0] for x in rb]), np.mean([x[1] for x in rb]), float(np.std([x[1] for x in rb], ddof=1) / np.sqrt(6))])
with open(OUT / 'stats.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['weights', 'series', 'peak_Q', 'peak_F', 'rms']); w.writerows(rows)
S = json.load(open(DV / 'out/struct.json'))['SQ_F07_pooled']
CHK = [['dcm_fq_peak_N (vDCMfqPeak 0.52)', S['neutron']['peakF'], rows[1][3]], ['dcm_fq_posN (vDCMfqPosN 1.49)', S['neutron']['peakQ'], rows[1][2]], ['dcm_fq_rms_N (vDCMfqRms 0.046)', S['neutron']['rms'], rows[1][4]],
       ['dcm_fq_posX (vDCMfqPosX 1.70)', S['xray']['peakQ'], rows[5][2]], ['dcm_fq_rms_X', S['xray']['rms'], rows[5][4]], ['cgenff_peak_N (SI v0: 0.62)', '', rows[2][3]], ['cgenff_rms_N (SI v0: 0.067)', '', rows[2][4]]]
with open(OUT / 'checks.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['quantity', 'value_dir', 'computed']); w.writerows(CHK)
for r in rows: print(r)
for c in CHK: print(c)
