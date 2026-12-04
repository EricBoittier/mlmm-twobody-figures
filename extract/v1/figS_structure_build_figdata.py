"""Provenance only (NOT run by reproduce_all.py): cut the inputs of SI Fig. si:fig:structure (v1) into data/figdata/v1_figS_structure/.
Final RI-MP2 models only; CGenFF rows are model-independent and come from the v0 inputs.
  rdf.csv          model,pair,r_A,g,se   pairs DCM_com, DCM_CC, DCM_ClCl, DCM_HCl, ACO_com, ACO_CC, ACO_OO, ACO_OH
                   ML/MM DCM: F07_dcm308 nvt009-014 (dcm_v1_values out/seg, g_COM rebinned 0.02->0.1 A as the values dir; site g copied from v1_fig05/rdf.csv); SE over 6 x 100 ps blocks
                   ML/MM ACO: F08_aco266 nvt001-009 (aco_v1_values out/aco_rdfs.npz, 0.1 A bins); site g copied from v1_fig06/rdf.csv; SE over 9 x 100 ps blocks
                   CGenFF: data/analysis/figure_uq_audit rdf_blocks_cg.npz (COM, ACO sites; 5 blocks) and v1_fig05/rdf.csv cgenff_nvt (DCM sites)
  orient_curves.csv model,r_A,g1,se_g1,g2,se_g2,anti_frac,se_anti_frac,GK,se_GK   acetone dipole orientation (CGenFF charges), SE over 5 time blocks
  orient_bars.csv  model,kind,rcut_A,frac,se,nnb       pair fractions within 6.0 / 7.4 A (antiparallel cos<-0.5, parallel cos>0.5)
  orient_box.csv   model,GK,se,mu_D,nframes,t_stride_ps
                   ML/MM: F08 nvt001-009 positions every 4 ps (225 frames), molecules made whole by MIC to atom 0, unweighted centroid, mu = sum q (r-centroid)
                   with CGenFF charges (-0.48 0.40 -0.23 -0.23 0.09x6; atom order O, C(O), CH3 C x2, 6 H); CGenFF: ir_redesign/ordering_frames_cgenff.npz (500 frames)
  checks.csv       quantity,value_dir,computed
Needs MLMM_ROOT (default ~/metatomic-runs)."""
import csv, glob, json, os, sys, time
from pathlib import Path
import numpy as np, h5py
from scipy.signal import find_peaks
REPO = Path(__file__).resolve().parents[2]; ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs"))); AN = ROOT / "analysis"
RUNS = AN / "mp2_dataset_2026-12-02/recreate/runs"; DV = AN / "dcm_v1_values_2026-12-04"; AV = AN / "aco_v1_values_2026-12-04"
OUT = REPO / "data/figdata/v1_figS_structure"; OUT.mkdir(parents=True, exist_ok=True)
D5 = REPO / "data/figdata/v1_fig05"; D6 = REPO / "data/figdata/v1_fig06"
CHK = []


def rd(p): return list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
def wr(path, header, rows):
    with open(path, 'w', newline='') as f: w = csv.writer(f); w.writerow(header); w.writerows(rows)


RDF = []   # model,pair,r,g,se
# ---------------- DCM
DR, RH = 0.02, 15.5
EDGES = np.arange(0, RH + DR / 2, DR); RC = 0.5 * (EDGES[1:] + EDGES[:-1]); SHELL = 4 / 3 * np.pi * (EDGES[1:] ** 3 - EDGES[:-1] ** 3)
RC1 = RC[:775].reshape(-1, 5).mean(1); SH1 = SHELL[:775].reshape(-1, 5).sum(1)
def rb(g): return (g[:775].reshape(-1, 5) * SHELL[:775].reshape(-1, 5)).sum(1) / SH1
zs = [np.load(DV / f'out/seg/F07_dcm308_nvt{i:03d}.npz') for i in range(9, 15)]
B = np.array([rb(z['g_COM']) for z in zs]); gm = B.mean(0); se = B.std(0, ddof=1) / np.sqrt(len(B))
RDF += [['mlmm', 'DCM_com', f'{r:.3f}', repr(float(g)), repr(float(s))] for r, g, s in zip(RC1, gm, se)]
V = float(np.mean([z['V'] for z in zs]))
pk, _ = find_peaks(gm); pk = [p for p in pk if gm[p] > 0.3][0]; mn = [q for q in find_peaks(-gm, prominence=0.01)[0] if q > pk][0]
cn = 307 / V * np.sum(gm[:mn + 1] * SH1[:mn + 1])
rs = json.load(open(DV / 'results.json'))['struct']['F07']['g_COM']
CHK += [['dcm_com_r1', rs['r1'], RC1[pk]], ['dcm_com_g1', rs['g1'], gm[pk]], ['dcm_com_rmin', rs['rmin'], RC1[mn]], ['dcm_com_CN(values dir 12.3)', 12.3, cn]]
CHK += [['dcm_ML_max_SE_g_r>=3A_com', '', se[RC1 >= 3].max()]]
site = {'DCM_CC': 'g_CC', 'DCM_ClCl': 'g_ClCl', 'DCM_HCl': 'g_HCl'}
mx = 0
for r in rd(D5 / 'rdf.csv'):
    if r['model'] not in ('mlmm_nvt', 'cgenff_nvt'): continue
    for pair, c in site.items():
        RDF.append([r['model'].replace('_nvt', ''), pair, r['r_A'], r[c], r['se_' + c[2:]]])
        if r['model'] == 'mlmm_nvt' and float(r['r_A']) >= 3: mx = max(mx, float(r['se_' + c[2:]]))
CHK += [['dcm_ML_max_SE_g_r>=3A_sites', '', mx]]
cz = np.load(REPO / 'data/analysis/figure_uq_audit/data/rdf_blocks_cg.npz')
r = cz['cg_DCM_r']; RDF += [['cgenff', 'DCM_com', f'{a:.3f}', repr(float(g)), repr(float(s))] for a, g, s in zip(r, cz['cg_DCM_com_g'], cz['cg_DCM_com_se'])]
# ---------------- ACO
az = np.load(AV / 'out/aco_rdfs.npz'); r = az['r']
RDF += [['mlmm', 'ACO_com', f'{a:.3f}', repr(float(g)), repr(float(s))] for a, g, s in zip(r, az['com'], az['com_se'])]
RDF_ACO = {'ACO_CC': 'CC', 'ACO_OO': 'OO', 'ACO_OH': 'OH'}
mxa = 0
for rr in rd(D6 / 'rdf.csv'):
    for pair, c in RDF_ACO.items():
        RDF.append([rr['model'].replace('_nvt', ''), pair, rr['r_A'], rr[c], rr['se_' + c]])
        if rr['model'] == 'mlmm_nvt' and float(rr['r_A']) >= 3: mxa = max(mxa, float(rr['se_' + c]))
r = cz['cg_ACO_r']; RDF += [['cgenff', 'ACO_com', f'{a:.3f}', repr(float(g)), repr(float(s))] for a, g, s in zip(r, cz['cg_ACO_com_g'], cz['cg_ACO_com_se'])]
sd = json.load(open(AV / 'out/structure_D.json'))
j = int(np.argmax(np.where(az['r'] >= 2, az['com'], 0)))
im = j + int(np.argmin(az['com'][j:j + 40])); ed = np.linspace(0, 16, 161); shell = 4 / 3 * np.pi * (ed[1:] ** 3 - ed[:-1] ** 3)
CHK += [['aco_com_r1', sd['com']['peak_r'], az['r'][j]], ['aco_com_g1', sd['com']['peak_g'], az['com'][j]], ['aco_com_rmin', sd['com']['first_min'], az['r'][im]],
        ['aco_com_CN', sd['com']['CN'], float(np.sum(az['com'][:im + 1] * shell[:im + 1]) * 266 / 32 ** 3)],
        ['aco_ML_max_SE_g_r>=3A (sites+COM; vRdfSE=0.02 shared with DCM)', 0.02, max(mxa, float((az['com_se'][az['r'] >= 3]).max()))]]
wr(OUT / 'rdf.csv', ['model', 'pair', 'r_A', 'g', 'se'], RDF)
# ---------------- orientation
EDG = np.arange(0.0, 15.0 + 1e-9, 0.25)
QC = np.array([-0.48, 0.40, -0.23, -0.23] + [0.09] * 6); L = 32.0; EA2D = 4.80320
def frame_hist(com, mu, box):
    n = len(com); d = com[:, None] - com[None]; d -= box * np.round(d / box); iu = np.triu_indices(n, 1); r = np.linalg.norm(d, axis=-1)[iu]
    mag = np.linalg.norm(mu, axis=-1); dots = (mu @ mu.T)[iu]; c = dots / (mag[:, None] * mag[None])[iu]
    return np.array([2 * np.histogram(r, EDG, weights=w)[0] for w in (np.ones_like(r), c, 1.5 * c ** 2 - 0.5, dots, (c < -0.5).astype(float), (c > 0.5).astype(float))]), float((mag ** 2).mean())
def order(com, mu, box, nblk=5):
    n = com.shape[1]; rc = 0.5 * (EDG[1:] + EDG[:-1])
    cur = {k: [] for k in ('g1', 'g2', 'GK', 'anti_frac', 'anti', 'par', 'nnb')}
    for idx in np.array_split(np.arange(len(com)), nblk):
        H = 0; m2 = 0
        for f in idx:
            h, m = frame_hist(com[f], mu[f], box[f]); H = H + h; m2 += m
        H = H / len(idx); m2 /= len(idx); cnt = np.where(H[0] > 0, H[0], np.nan)
        cur['g1'].append(H[1] / cnt); cur['g2'].append(H[2] / cnt); cur['GK'].append(1 + np.cumsum(H[3] / n) / m2); cur['anti_frac'].append(H[4] / cnt)
        cur['anti'].append(np.cumsum(H[4] / n)); cur['par'].append(np.cumsum(H[5] / n)); cur['nnb'].append(np.cumsum(H[0] / n))
    M2 = (mu.astype(float).sum(1) ** 2).sum(-1); m2 = (mu.astype(float) ** 2).sum(-1).mean(1)
    blk = [M2[i].mean() / (n * m2[i].mean()) for i in np.array_split(np.arange(len(M2)), nblk)]
    return rc, {k: np.array(v) for k, v in cur.items()}, (float(M2.mean() / (n * m2.mean())), float(np.std(blk, ddof=1) / np.sqrt(nblk))), float(np.sqrt(m2.mean()) * EA2D)
mse = lambda a: (a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a)))
t0 = time.time(); COM = []; MU = []
STRIDE = 40
for s in sorted(glob.glob(str(RUNS / 'aco_final_s0/F08_aco266/nvt0[0-9][0-9]')))[1:]:
    with h5py.File(glob.glob(s + '/*_nvt.h5')[0], 'r') as f:
        P = f['positions'][::STRIDE].astype(float).reshape(-1, 266, 10, 3)
    d = P - P[:, :, :1]; d -= L * np.round(d / L); W = P[:, :, :1] + d; c = W.mean(2)
    COM.append(c); MU.append((QC[None, None, :, None] * (W - c[:, :, None])).sum(2)); print(os.path.basename(s), len(P), round(time.time() - t0), flush=True)
COM = np.concatenate(COM); MU = np.concatenate(MU); BOX = np.full((len(COM), 3), L)
res = {}
res['mlmm'] = order(COM, MU, BOX)
z = np.load(REPO / 'data/figdata/ir_redesign/ordering_frames_cgenff.npz'); res['cgenff'] = order(z['com'].astype(float), z['mu'].astype(float), z['box'].astype(float))
nfr = {'mlmm': len(COM), 'cgenff': len(z['com'])}; strd = {'mlmm': 4.0, 'cgenff': 4.0}
rows = []
for tag, (rc, c, gk, mu_D) in res.items():
    cols = [mse(c[k]) for k in ('g1', 'g2', 'anti_frac', 'GK')]
    for i in range(len(rc)): rows.append([tag, f'{rc[i]:.3f}'] + sum([[repr(float(m[i])), repr(float(e[i]))] for m, e in cols], []))
wr(OUT / 'orient_curves.csv', ['model', 'r_A', 'g1', 'se_g1', 'g2', 'se_g2', 'anti_frac', 'se_anti_frac', 'GK', 'se_GK'], rows)
bars = []; box = []
for tag, (rc, c, gk, mu_D) in res.items():
    for kind in ('anti', 'par'):
        for r1 in (6.0, 7.4):
            j = int(np.argmin(abs(rc + 0.125 - r1))); f, fe = mse(c[kind][:, j:j + 1] / c['nnb'][:, j:j + 1]); n_, _ = mse(c['nnb'][:, j:j + 1])
            bars.append([tag, kind, r1, repr(float(f[0])), repr(float(fe[0])), repr(float(n_[0]))])
    box.append([tag, repr(gk[0]), repr(gk[1]), repr(mu_D), nfr[tag], strd[tag]])
wr(OUT / 'orient_bars.csv', ['model', 'kind', 'rcut_A', 'frac', 'se', 'nnb'], bars); wr(OUT / 'orient_box.csv', ['model', 'GK', 'se', 'mu_D', 'nframes', 't_stride_ps'], box)
for b in bars: print(b)
for b in box: print(b)
wr(OUT / 'checks.csv', ['quantity', 'value_dir', 'computed'], CHK)
for c in CHK: print('check', c)
