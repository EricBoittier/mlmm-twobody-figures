"""Provenance only (NOT run by reproduce_all.py): cut the inputs of Fig. 5 (liquid DCM) and Fig. 6 (liquid acetone) v1 into
data/figdata/v1_fig05/ and v1_fig06/.  Final RI-MP2 models only (DCM prod_final_dcm_f32l1t2_s2, ACO prod_final_aco_f32l1t2_s0).
Needs MLMM_ROOT (default ~/metatomic-runs) = root holding analysis/.  Uses only the CGenFF and experimental rows of the v0 inputs
(data/figdata/dcm_aco, data/expt_rdf, data/analysis/figure_uq_audit); every ML/MM row is from the final-model runs:

  density_ml.csv     <- recreate/runs/dcm_final_s2/F01-F03_dcm/npt000-013 (DCM, 1400 ps, 439 mol) and aco_final_s0/F04-F06_aco/npt000-004 (ACO, 500 ps,
                        379 mol): h5 datasets time_ps and density_g_cm3, segments concatenated, 1 ps block means.  Discarded equilibration:
                        DCM 700 ps (npt000-006; later segments equipartitioned, dcm_v1_values README), ACO 100 ps (npt000).
  density_cgenff.csv <- v0 data/figdata/dcm_aco/{dcm,aco}_a_density.csv, model == cgenff only (one replica)
  rdf_*.csv          <- DCM: dcm_v1_values_2026-12-04/out/seg/*.npz (per-segment pooled partial g(r)): NVT = F07 nvt009-014 (SE over 6 blocks),
                        NpT = F01-F03 npt007-013 pooled per replica (mean and SE over 3 replicas); CGenFF = v0 dcm_b_rdf.csv rows cgenff_*;
                        ACO: aco_v1_values_2026-12-04/out/aco_rdfs.npz (F08 NVT nvt001-009, 0.1 A bins, SE over 9 blocks); CGenFF = v0
                        figure_uq_audit rdf_blocks_cg.npz (cg_ACO_*).  References = data/expt_rdf/*.csv (RMC Pothoczki 2010; EPSR McLain 2006).
  peaks.csv          <- first-maximum position/height: ML/MM and CGenFF with the dcm_v1_values estimator (5-bin running mean, scipy find_peaks
                        prominence 0.02, first maximum > 0.3; ACO: argmax for r >= 2 A, O-H(methyl) = first local maximum above g = 0.3, 2.75 A (aco_v1_values: g_max_2p0_3p0 = 0.881));
                        references = raw argmax in the window used by v0, flagged when the maximum sits on the window edge.
  b2_*.csv           <- recreate/runs/dcm_final_s2/F27_dcm/virial_B2/results/B2_table.csv and aco_final_s0/F28_aco/virial_B2/results/B2_table.csv
                        (potential hybrid = as simulated, hybrid_lr = with the analytic LJ tail; B_cl+qm1 and B_tot_se), CGenFF and experiment rows from v0.
  checks.csv         <- headline numbers computed here vs the values of dcm_v1_values / aco_v1_values (results.json)
Missing on purpose: lambda_eps-scaled B2 of the FINAL models (refit still running).
"""
import csv, glob, json, os
from pathlib import Path
import numpy as np, h5py
from scipy.signal import find_peaks

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs")))
AN = ROOT / "analysis"; RUNS = AN / "mp2_dataset_2026-12-02/recreate/runs"
DV = AN / "dcm_v1_values_2026-12-04"; AV = AN / "aco_v1_values_2026-12-04"
V0 = REPO / "data/figdata/dcm_aco"; EXPD = REPO / "data/expt_rdf"
D5 = REPO / "data/figdata/v1_fig05"; D6 = REPO / "data/figdata/v1_fig06"
D5.mkdir(parents=True, exist_ok=True); D6.mkdir(parents=True, exist_ok=True)
CHK = []


def rd(p):
    return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))


def wr(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


# ---------------------------------------------------------------- density
def density(lanes, nseg, disc, ndisc_seg, tag, exp, mol):
    rows = []; means = []
    for lane in lanes:
        T = []; Y = []; t0 = 0.0
        for s in range(nseg):
            with h5py.File(glob.glob(f'{lane}/npt{s:03d}/pbc_npt_jaxmd_npt.h5')[0], 'r') as h:
                t = np.asarray(h['time_ps'][:], float); y = np.asarray(h['density_g_cm3'][:], float)
            T.append(t0 + t); Y.append(y); t0 += t[-1]
        t = np.concatenate(T); y = np.concatenate(Y); rep = Path(lane).name[:3]
        nb = int(np.floor(t[-1]))
        for b in range(nb):
            m = (t > b) & (t <= b + 1)
            if m.any(): rows.append([mol, rep, b + 0.5, repr(float(y[m].mean()))])
        sel = t > disc; means.append(float(y[sel].mean()))
        print(mol, rep, 'ps', round(t[-1], 1), 'rho(t>%g ps)' % disc, round(means[-1], 4))
    m = np.mean(means); se = np.std(means, ddof=1) / np.sqrt(len(means))
    print(mol, 'mean', round(m, 4), '+-', round(se, 4)); return rows, means, m, se


dc = [str(RUNS / f'dcm_final_s2/F0{i}_dcm') for i in (1, 2, 3)]
ac = [str(RUNS / f'aco_final_s0/F0{i}_aco') for i in (4, 5, 6)]
rd_, md_, mm_, se_ = density(dc, 14, 700.0, 7, 'dcm', 1.316, 'dcm')
ra_, ma_, ma_m, ma_se = density(ac, 5, 100.0, 1, 'aco', 0.7847, 'aco')
wr(D5 / 'density_ml.csv', ['model', 'replica', 't_ps', 'rho_g_cm3'], [['mlmm'] + r[1:] for r in rd_])
wr(D6 / 'density_ml.csv', ['model', 'replica', 't_ps', 'rho_g_cm3'], [['mlmm'] + r[1:] for r in ra_])
CHK += [['dcm_rho_mean', 1.3080, mm_], ['dcm_rho_se', 0.0024, se_], ['dcm_rho_a', 1.3038, md_[0]], ['dcm_rho_b', 1.3079, md_[1]], ['dcm_rho_c', 1.3122, md_[2]],
        ['aco_rho_mean', 0.8360, ma_m], ['aco_rho_se', 0.0007, ma_se], ['aco_rho_a', 0.8348, ma_[0]], ['aco_rho_b', 0.8373, ma_[1]], ['aco_rho_c', 0.8358, ma_[2]]]
wr(D5 / 'density_meta.csv', ['key', 'value'], [['exp_g_cm3', 1.316], ['discard_ps', 700], ['n_mol', 439]])
wr(D6 / 'density_meta.csv', ['key', 'value'], [['exp_g_cm3', 0.7847], ['discard_ps', 100], ['n_mol', 379]])
for kind, D in (('dcm', D5), ('aco', D6)):
    R = [r for r in rd(V0 / f'{kind}_a_density.csv') if r['model'] == 'cgenff']
    wr(D / 'density_cgenff.csv', ['model', 'replica', 't_ps', 'rho_g_cm3'], [[r['model'], r['replica'], r['t_ps'], r['rho_g_cm3']] for r in R])

# ---------------------------------------------------------------- DCM RDFs
S = DV / 'out/seg'; DR, RH = 0.02, 15.5
EDGES = np.arange(0, RH + DR / 2, DR); RC = 0.5 * (EDGES[1:] + EDGES[:-1])
RC1 = RC[:775].reshape(-1, 5).mean(1)


def peaks(g, r, rmax=12.0, smooth=5):
    m = r <= rmax; gs = np.convolve(g, np.ones(smooth) / smooth, mode='same') if smooth > 1 else g
    pk, _ = find_peaks(gs[m], prominence=0.02); first = [p for p in pk if gs[p] > 0.3]
    p = first[0]; return float(r[p]), float(gs[p])


PAIRS = [('g_C-C', 'g_CC'), ('g_Cl-Cl', 'g_ClCl'), ('g_Cl-H', 'g_HCl')]
nvt = [np.load(f'{S}/F07_dcm308_nvt{i:03d}.npz') for i in range(9, 15)]
npt = {l: [np.load(f'{S}/{l}_npt{i:03d}.npz') for i in range(7, 14)] for l in ('F01_dcm', 'F02_dcm', 'F03_dcm')}
nv = {k: np.array([z[k] for z in nvt]) for k, _ in PAIRS}
npp = {k: np.array([np.mean([z[k] for z in v], 0) for v in npt.values()]) for k, _ in PAIRS}
cg = [r for r in rd(V0 / 'dcm_b_rdf.csv') if r['model'] in ('cgenff_nvt', 'cgenff_npt')]
m12 = RC <= 12.0
rows = []
for k, kk in PAIRS:
    pass
hdr = ['model', 'r_A'] + [c for _, c in PAIRS] + ['se_' + c[2:] for _, c in PAIRS]
for name, A in (('mlmm_nvt', nv), ('mlmm_npt', npp)):
    for i in np.where(m12)[0]:
        rows.append([name, f'{RC[i]:.3f}'] + [repr(float(A[k].mean(0)[i])) for k, _ in PAIRS] + [repr(float(A[k].std(0, ddof=1)[i] / np.sqrt(len(A[k])))) for k, _ in PAIRS])
for r in cg:
    rows.append([r['model'], r['r_A'], r['g_CC'], r['g_ClCl'], r['g_HCl'], r['se_CC'], r['se_ClCl'], r['se_HCl']])
wr(D5 / 'rdf.csv', hdr, [r for r in rows if float(r[1]) <= 12.0])
pk = []
for name, A in (('mlmm_nvt', nv), ('mlmm_npt', npp)):
    for k, c in PAIRS:
        r1, g1 = peaks(A[k].mean(0), RC); pk.append([name, c, r1, g1])
for mdl in ('cgenff_nvt', 'cgenff_npt'):
    R = [r for r in cg if r['model'] == mdl]; r = np.array([float(x['r_A']) for x in R])
    for k, c in PAIRS:
        g = np.array([float(x[c]) for x in R]); r1, g1 = peaks(g, r); pk.append([mdl, c, r1, g1])
REFW = {'g_CC': ('dcm_cc.csv', 3.0, 6.0), 'g_ClCl': ('dcm_clcl.csv', 3.0, 5.0), 'g_HCl': ('dcm_hcl.csv', 2.2, 3.6)}
refrows = []
for c, (fn, lo, hi) in REFW.items():
    R = rd(EXPD / fn); r = np.array([float(x['r_A']) for x in R]); g = np.array([float(x['g']) for x in R])
    refrows += [['rmc_' + c, f'{a:.4f}', f'{b:.5f}'] for a, b in zip(r, g)]
    m = (r >= lo) & (r <= hi); i = int(np.argmax(g[m])); rin = r[m]
    edge = rin[i] >= rin[-2] or rin[i] <= rin[1]
    pk.append(['rmc', c, '' if edge else float(rin[i]), '' if edge else float(g[m][i])])
wr(D5 / 'rdf_ref.csv', ['series', 'r_A', 'g'], refrows)
st = json.load(open(DV / 'results.json'))['struct']['F07']
for (k, c), key in zip(PAIRS, ('g_C-C', 'g_Cl-Cl', 'g_Cl-H')):
    p = [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == c][0]
    CHK += [[f'dcm_{c}_r1', st[key]['r1'], p[2]], [f'dcm_{c}_g1', st[key]['g1'], p[3]]]
wr(D5 / 'peaks.csv', ['series', 'pair', 'r1_A', 'g1'], pk)

# ---------------------------------------------------------------- ACO RDFs
z = np.load(AV / 'out/aco_rdfs.npz'); cz = np.load(REPO / 'data/analysis/figure_uq_audit/data/rdf_blocks_cg.npz')
r = z['r']; PA = [('CC', 'C(O)-C(O)'), ('OH', 'O-H(methyl)'), ('OO', 'O-O')]
wr(D6 / 'rdf.csv', ['model', 'r_A'] + [k for k, _ in PA] + ['se_' + k for k, _ in PA],
   [['mlmm_nvt', f'{r[i]:.3f}'] + [repr(float(z[k][i])) for k, _ in PA] + [repr(float(z[k + '_se'][i])) for k, _ in PA] for i in range(len(r))]
   + [['cgenff_nvt', f'{cz["cg_ACO_r"][i]:.3f}'] + [repr(float(cz[f'cg_ACO_{n}_g'][i])) for _, n in PA] + [repr(float(cz[f'cg_ACO_{n}_se'][i])) for _, n in PA] for i in range(len(cz['cg_ACO_r']))])
pk = []


def acopk(k, r, g):
    if k == 'OH':   # first local maximum above g = 0.3 (the weak contact maximum; the largest g below 4 A, 3.95 A, is the rising edge of the broad maximum)
        j = next(i for i in range(1, len(g) - 1) if g[i] > 0.3 and g[i] > g[i - 1] and g[i] >= g[i + 1])
    else:
        j = int(np.argmax(np.where(r >= 2.0, g, 0)))
    return float(r[j]), float(g[j])


for k, n in PA:
    pk.append(['mlmm_nvt', k] + list(acopk(k, r, z[k]))); pk.append(['cgenff_nvt', k] + list(acopk(k, cz['cg_ACO_r'], cz[f'cg_ACO_{n}_g'])))
AREF = {'CC': ('aco_cc.csv', 3.0, 6.0), 'OH': ('aco_oh.csv', 1.8, 3.6), 'OO': ('aco_oo.csv', 3.0, 6.5)}
refrows = []
for k, (fn, lo, hi) in AREF.items():
    R = rd(EXPD / fn); rr = np.array([float(x['r_A']) for x in R]); g = np.array([float(x['g']) for x in R])
    refrows += [['epsr_' + k, f'{a:.4f}', f'{b:.5f}'] for a, b in zip(rr, g)]
    m = (rr >= lo) & (rr <= hi); i = int(np.argmax(g[m])); rin = rr[m]; edge = rin[i] >= rin[-2] or rin[i] <= rin[1]
    pk.append(['epsr', k, '' if edge else float(rin[i]), '' if edge else float(g[m][i])])
wr(D6 / 'rdf_ref.csv', ['series', 'r_A', 'g'], refrows)
wr(D6 / 'peaks.csv', ['series', 'pair', 'r1_A', 'g1'], pk)
sd = json.load(open(AV / 'out/structure_D.json'))
CHK += [['aco_CC_r1', sd['CC']['peak_r'], [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == 'CC'][0][2]],
        ['aco_CC_g1', sd['CC']['peak_g'], [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == 'CC'][0][3]],
        ['aco_OO_r1', sd['OO']['peak_r'], [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == 'OO'][0][2]],
        ['aco_OO_g1', sd['OO']['peak_g'], [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == 'OO'][0][3]],
        ['aco_OH_g_contact_max(g_max_2p0_3p0)', sd['OH']['g_max_2p0_3p0'], [x for x in pk if x[0] == 'mlmm_nvt' and x[1] == 'OH'][0][3]]]

# ---------------------------------------------------------------- B2
for mol, D, tab, ser_cg, exps in (('dcm', D5, RUNS / 'dcm_final_s2/F27_dcm/virial_B2/results/B2_table.csv', 'cgenff', ['exp_NagahamaHirata1970_corr']),
                                  ('aco', D6, RUNS / 'aco_final_s0/F28_aco/virial_B2/results/B2_table.csv', 'cgenff', ['exp_LemmonSpan2006_EOS', 'exp_NagahamaHirata1970_corr'])):
    out = []
    for r_ in rd(tab):
        s = {'hybrid': 'mlmm', 'hybrid_lr': 'mlmm_untrunc'}[r_['potential']]
        out.append([s, r_['T_K'], r_['B_cl+qm1'], r_['B_tot_se']])
    V = rd(V0 / f'{mol}_c_B2.csv')
    for r_ in V:
        if r_['series'] == ser_cg or r_['series'] in exps: out.append([r_['series'], r_['T_K'], r_['B2_cm3mol'], r_['B2_se']])
    wr(D / 'b2.csv', ['series', 'T_K', 'B2_cm3mol', 'B2_se'], out)
    for s, k_ in (('mlmm', 'hybrid'), ('mlmm_untrunc', 'hybrid_lr')):
        v = [x for x in out if x[0] == s and float(x[1]) == 300][0]; print(mol, s, '300 K', v[2], v[3])
CHK += [['dcm_B2_300', -606, float([x for x in rd(D5 / 'b2.csv') if x['series'] == 'mlmm' and float(x['T_K']) == 300][0]['B2_cm3mol'])],
        ['dcm_B2_300_untrunc', -649, float([x for x in rd(D5 / 'b2.csv') if x['series'] == 'mlmm_untrunc' and float(x['T_K']) == 300][0]['B2_cm3mol'])],
        ['aco_B2_300', -1585, float([x for x in rd(D6 / 'b2.csv') if x['series'] == 'mlmm' and float(x['T_K']) == 300][0]['B2_cm3mol'])]]
wr(D5 / 'checks.csv', ['quantity', 'value_dir', 'computed'], [c for c in CHK if c[0].startswith('dcm')])
wr(D6 / 'checks.csv', ['quantity', 'value_dir', 'computed'], [c for c in CHK if c[0].startswith('aco')])
for c in CHK: print('check', c)
print('MISSING: lambda_eps-scaled B2 (with and without LJ tail) of the final DCM and ACO ML/MM models')
