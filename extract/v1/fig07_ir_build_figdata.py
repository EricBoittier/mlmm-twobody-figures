"""Provenance only (NOT run by reproduce_all.py): cut the inputs of Fig. 7 (acetone IR, main text) and SI Figs. D8/D9 into data/figdata/v1_fig07_ir/.
FINAL RI-MP2 models only (ACO prod_final_aco_f32l1t2_s0, DCM prod_final_dcm_f32l1t2_s2); CGenFF and experiment rows are model-independent and come from the v0 bundles.
Estimator = analysis/aco_v1_values_2026-12-04/scripts/s03_ir.py (handoff ir_shifts.py: tau 2 ps half-Hann, 5 time blocks liquid / molecule x 5 blocks gas,
fixed-CGenFF-charge dipole 'harmonic' w^2 C line shape, 5 ps discarded), re-run WITHOUT the bootstrap; SEs are copied from the values json.  Needs ~10 min, CPU, ~8 GB.
  aco_spectra.csv        wn, liquid, gas_pooled, gas_run1..9   (unnormalised w^2 C, 0-4200 cm-1)     [F11_aco266/nve001, F14_aco]
  dcm_spectra.csv        same for DCM (liquid dcm_final_s2_eqp/F13_dcm308/nve001; gas dcm_final_s2/F15_dcm, 3 runs; 10 blocks)
  aco_peaks.csv          dipole peaks / centroids / bond peaks recomputed here (s03 estimator, window = bond peak +-40) -> gate vs results.json
  gk_aco.csv             cumulative Kirkwood G_K(r) (CGenFF-charge dipoles of whole molecules, centroid distances, 0.25 A bins): ML/MM = F08_aco266 nvt001-009
                         (450 frames, 2 ps stride, SE over 9 segments); CGenFF = v0 ir_redesign/ordering_frames_cgenff.npz (same code, 5 blocks)
  cgenff_spectra.csv     CGenFF ACO liquid/gas (ir_redesign/ir_full_spectra.npz) and DCM liquid (handoff s2_ir_spectra.npz), unnormalised
  expt_spectra.csv       NIST experimental spectra (acodcm_exp_ir.load_exp), normalised to the maximum in 450-3400
  d9.json                numbers of D9/main (c) copied from aco_v1_values/results.json + v0 ir_b_shifts.csv (CGenFF) + tau variants
  checks.csv             values dirs vs this extract
"""
import csv, glob, json, os, sys, time
from pathlib import Path
import numpy as np, h5py
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs")))
AN = ROOT / "analysis"; RUNS = AN / "mp2_dataset_2026-12-02/recreate/runs"; AV = AN / "aco_v1_values_2026-12-04"
sys.path.insert(0, str(ROOT / "handoff/pbc_mlmm_2026-09-26/scripts/s2")); sys.path.insert(0, str(REPO / "scripts"))
import ir_shifts as I
import acodcm_exp_ir as E
OUT = REPO / "data/figdata/v1_fig07_ir"; OUT.mkdir(parents=True, exist_ok=True)
NB5 = 5; DISC = 5.0; TAU = 2.0; WMAX = 4200.0
CHK = []
t0 = time.time()


def chk(name, got, ref, tol, note=''):
    CHK.append((name, float(got), float(ref), abs(float(got) - float(ref)), tol, 'OK' if abs(got - ref) <= tol else 'FAIL', note))
    print(CHK[-1], flush=True)


def load_liq(seg, mol, apm, nblk):
    hf = glob.glob(seg + '/pbc_nve_jaxmd_*nve*.h5')[0]; f = h5py.File(hf, 'r'); t = f['time_ps'][:]; dt = float(np.median(np.diff(t)))
    L = float(np.load(seg + '/handoff/state.npz')['cell'][0, 0]); i0 = int(np.searchsorted(t, t[0] + DISC - 1e-6)); nt = (len(t) - i0) // nblk * nblk
    P = f['positions']; get = lambda s: I._whole(P[i0 + s.start:i0 + s.stop], apm, L)
    return I.TSet('liq', mol, 'liquid', 'final', 'jaxmd', nt, P.shape[1] // apm, dt, float(f['temperature'][i0:i0 + nt].mean()), get, dict(file=hf, L=L)), dt


def spectra_to(ts_liq, gas_files, mol, nblk, dt, csvname, with_coords=False):
    nlag = int(round(TAU / dt)); muL = I.fixed_dipoles(ts_liq)
    dL = I.block_acfs(muL.sum(1)[:, None, :], nlag, nblk); del muL
    cols = {}; dG = []; gas = []
    for fn in gas_files:
        d = np.load(fn, allow_pickle=True); pos = d['pos']; n = len(d['t_ps']) // nblk * nblk; pos = pos[:n]
        ts = I.TSet(os.path.basename(fn), mol, 'gas', 'final', 'jaxmd', n, pos.shape[1], dt, 0., lambda s, pos=pos: pos[s].astype(np.float64), {})
        mu = I.fixed_dipoles(ts)
        dG.append(np.concatenate([I.block_acfs(mu[:, i:i + 1], nlag, nblk) for i in range(mu.shape[1])]))
        gas.append((ts, pos)); print('gas', os.path.basename(fn), time.time() - t0, flush=True)
    wn, IL = I.spec(dL.mean(0), dt, 300., 'harmonic'); m = wn <= WMAX
    cols['liquid'] = IL[m]; cols['gas_pooled'] = I.spec(np.concatenate(dG).mean(0), dt, 300., 'harmonic')[1][m]
    for k, u in enumerate(dG): cols[f'gas_run{k + 1}'] = I.spec(u.mean(0), dt, 300., 'harmonic')[1][m]
    with open(OUT / csvname, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['wn_cm1'] + list(cols)); w.writerows([[f'{wn[m][i]:.4f}'] + [f'{cols[c][i]:.6e}' for c in cols] for i in range(m.sum())])
    return dict(dL=dL, dG=dG, dt=dt, wn=wn, nlag=nlag)


# ------------------------------------------------------------------ ACO (s03 path, no bootstrap)
def aco():
    r = json.load(open(AV / 'out/ir300.json'))
    seg = str(RUNS / 'aco_final_s0/F11_aco266/nve001'); ts, dt = load_liq(seg, 'ACO', 10, NB5)
    gf = sorted(glob.glob(str(RUNS / 'aco_final_s0/F14_aco/aco_gas_T300_s*.npz'))); assert len(gf) == 9
    # bond-coordinate peaks (window centres) exactly as s03
    valsL = I.coord_values(ts); nlag = int(round(TAU / dt))
    cL = I.block_acfs(valsL['CO_stretch'][..., None], nlag, NB5); print('liq coords', time.time() - t0, flush=True)
    bondG = []; gas_bond_runs = []
    for fn in gf:
        d = np.load(fn, allow_pickle=True); pos = d['pos']; n = len(d['t_ps']) // NB5 * NB5
        g = I.TSet('g', 'ACO', 'gas', 'final', 'jaxmd', n, pos.shape[1], dt, 0., lambda s, pos=pos: pos[:n][s].astype(np.float64), {})
        x = I.coord_values(g)['CO_stretch']; u = np.concatenate([I.block_acfs(x[:, i:i + 1, None], nlag, NB5) for i in range(x.shape[1])]); gas_bond_runs.append(u)
    cG = np.concatenate(gas_bond_runs)
    pk = lambda u: float(I.peak(*I.spec(u.mean(0), dt, 300., 'power'), 1500, 2000))
    nuL, nuG = pk(cL), pk(cG); nuR = [pk(u) for u in gas_bond_runs]
    S = spectra_to(ts, gf, 'ACO', NB5, dt, 'aco_spectra.csv'); wn = S['wn']
    def dip(u, nuc, kind):
        w, Ii = I.spec(u.mean(0), dt, 300., 'harmonic'); p = I.peak(w, Ii, nuc - 40, nuc + 40)
        return float(p) if kind == 'peak' else float(I.centroid(w, Ii, nuc - 40, nuc + 40, p))
    rows = [('liquid_bond', nuL), ('gas_pooled_bond', nuG), ('liquid_dip_peak', dip(S['dL'], nuL, 'peak')), ('gas_pooled_dip_peak', dip(np.concatenate(S['dG']), nuG, 'peak')),
            ('liquid_dip_centroid', dip(S['dL'], nuL, 'c')), ('gas_pooled_dip_centroid', dip(np.concatenate(S['dG']), nuG, 'c'))]
    runs = [dip(u, c, 'peak') for u, c in zip(S['dG'], nuR)]
    rows += [(f'gas_run{k + 1}_dip_peak', v) for k, v in enumerate(runs)] + [(f'gas_run{k + 1}_bond_peak', v) for k, v in enumerate(nuR)]
    with open(OUT / 'aco_peaks.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['quantity', 'cm1']); w.writerows([(k, f'{v:.4f}') for k, v in rows])
    m = r['main']
    chk('aco liquid bond peak', nuL, m['bond']['liq'], 0.05); chk('aco gas pooled bond peak', nuG, m['bond']['gas'], 0.05)
    chk('aco liquid dipole peak', rows[2][1], m['peak']['liq'], 0.05); chk('aco gas pooled dipole peak', rows[3][1], m['peak']['gas'], 0.05)
    chk('aco liquid dipole centroid', rows[4][1], m['cent']['liq'], 0.05); chk('aco gas pooled dipole centroid', rows[5][1], m['cent']['gas'], 0.05)
    for k in range(9): chk(f'aco gas run {k + 1} dipole peak', runs[k], m['gas_run_dip'][k], 0.05); chk(f'aco gas run {k + 1} bond peak', nuR[k], m['gas_run_bond'][k], 0.05)
    mean9 = float(np.mean(runs)); chk('vACOirGasPeak (mean of nine dipole peaks)', mean9, 1754.7, 0.05); chk('vACOirShiftPeakNine', rows[2][1] - mean9, -15.3, 0.05)
    chk('vIRpeakA (pooled gas)', rows[2][1] - rows[3][1], -16.2, 0.05); chk('vACOirShiftBond', nuL - nuG, -13.1, 0.05)
    return S


# ------------------------------------------------------------------ DCM spectra
def dcm():
    seg = str(RUNS / 'dcm_final_s2_eqp/F13_dcm308/nve001'); NB = 10; ts, dt = load_liq(seg, 'DCM', 5, NB)
    gf = sorted(glob.glob(str(RUNS / 'dcm_final_s2/F15_dcm/dcm_gas_T300_s*.npz'))); assert len(gf) == 3
    spectra_to(ts, gf, 'DCM', NB, dt, 'dcm_spectra.csv')


# ------------------------------------------------------------------ Kirkwood
EDGES = np.arange(0.0, 15.0 + 1e-9, 0.25)


def hist_frame(com, mu, box):
    n = len(com); d = com[:, None] - com[None]; d -= box * np.round(d / box); iu = np.triu_indices(n, 1); r = np.linalg.norm(d, axis=-1)[iu]
    dots = (mu @ mu.T)[iu]
    return np.array([2 * np.histogram(r, EDGES, weights=w)[0] for w in (np.ones_like(r), dots)]), float((mu ** 2).sum(-1).mean())


def gk_curves(frames, nblk_idx):
    """frames: list of (com, mu, box); nblk_idx: list of index arrays (blocks).  Returns r, per-block G_K(r)."""
    n = frames[0][0].shape[0]; rc = 0.5 * (EDGES[1:] + EDGES[:-1]); out = []
    for idx in nblk_idx:
        H = 0; m2 = 0
        for i in idx:
            h, m = hist_frame(*frames[i]); H = H + h; m2 += m
        H = H / len(idx); m2 /= len(idx); out.append(1 + np.cumsum(H[1] / n) / m2)
    return rc, np.array(out)


def kirkwood():
    q = I.CHG['ACO']; frames = []; blocks = []
    for k in range(1, 10):
        h = glob.glob(str(RUNS / f'aco_final_s0/F08_aco266/nvt{k:03d}/pbc_nvt_jaxmd_nvt.h5'))[0]; f = h5py.File(h, 'r')
        L = float(np.load(os.path.dirname(h) + '/handoff/state.npz')['cell'][0, 0]); idx = []
        for i in range(19, 1000, 20):                                  # 2 ps stride (frames every 0.1 ps; first at 2.0 ps)
            X = I._whole(f['positions'][i:i + 1], 10, L)[0]; com = X.mean(1); mu = (q[None, :, None] * (X - com[:, None])).sum(1)
            idx.append(len(frames)); frames.append((com, mu, np.array([L] * 3)))
        blocks.append(np.array(idx)); print('F08 nvt%03d' % k, len(frames), time.time() - t0, flush=True)
    rc, G = gk_curves(frames, blocks); m, se = G.mean(0), G.std(0, ddof=1) / np.sqrt(len(G))
    z = np.load(REPO / 'data/figdata/ir_redesign/ordering_frames_cgenff.npz'); fr = [(z['com'][i].astype(float), z['mu'][i].astype(float), z['box'][i].astype(float)) for i in range(len(z['com']))]
    rcc, Gc = gk_curves(fr, np.array_split(np.arange(len(fr)), 5)); mc, sec = Gc.mean(0), Gc.std(0, ddof=1) / np.sqrt(len(Gc))
    # box value G_K = <M^2>/(N <m^2>) of the ML/MM frames
    M2 = np.array([(f_[1].sum(0) ** 2).sum() for f_ in frames]); m2 = np.array([(f_[1] ** 2).sum(-1).mean() for f_ in frames]); box = [M2[b].mean() / (266 * m2[b].mean()) for b in blocks]
    with open(OUT / 'gk_aco.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['r_A', 'GK_mlmm', 'GK_mlmm_se', 'GK_cgenff', 'GK_cgenff_se'])
        for i in range(len(rc)): w.writerow([f'{rc[i]:.4f}', f'{m[i]:.5f}', f'{se[i]:.5f}', f'{mc[i]:.5f}', f'{sec[i]:.5f}'])
    j5, j11 = np.argmin(abs(rc - 5.125)), np.argmin(abs(rc - 11.125))
    json.dump(dict(nframes=len(frames), nseg=9, mlmm=dict(GK5=float(m[j5]), GK5_se=float(se[j5]), GK11=float(m[j11]), GK11_se=float(se[j11]), GKmax=float(m[8:].max()), rmax=float(rc[8:][np.argmax(m[8:])]),
                  GKbox=float(np.mean(box)), GKbox_se=float(np.std(box, ddof=1) / 3)),
                   cgenff=dict(GK5=float(mc[j5]), GK11=float(mc[j11]))), open(OUT / 'gk_aco_numbers.json', 'w'), indent=1)
    print('GK ML/MM G(5.1)', m[j5], 'G(11.1)', m[j11], 'max', m.max(), rc[np.argmax(m)], 'box', np.mean(box))


# ------------------------------------------------------------------ CGenFF, experiment, D9 numbers
def refs():
    S = np.load(REPO / 'data/figdata/ir_redesign/ir_full_spectra.npz'); H = np.load(REPO / 'data/handoff/pbc_mlmm/results/s2_ir_spectra.npz')
    with open(OUT / 'cgenff_spectra.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['system', 'wn_cm1', 'intensity'])
        for tag, wn, y in (('aco_liquid', S['cgenff_liquid_wn'], S['cgenff_liquid_I']), ('aco_gas', S['cgenff_gas_wn'], S['cgenff_gas_I']),
                           ('dcm_liquid', H['dcm_cgenff_liquid|fixed CGenFF charges|wn'], H['dcm_cgenff_liquid|fixed CGenFF charges|I'])):
            m = wn <= WMAX; w.writerows([(tag, f'{a:.4f}', f'{b:.6e}') for a, b in zip(wn[m], y[m])])
    with open(OUT / 'expt_spectra.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['molecule', 'phase', 'label', 'wn_cm1', 'intensity_norm'])
        for mol in ('DCM', 'ACO'):
            for ph in ('liquid', 'gas'):
                e = E.load_exp(mol, ph)
                if e is None: continue
                wn, A, lab, _ = e; m = (wn >= 400) & (wn <= 3400) & np.isfinite(A); w.writerows([(mol, ph, lab, f'{a:.3f}', f'{b:.5f}') for a, b in zip(wn[m], A[m])])
    r = json.load(open(AV / 'results.json')); i3, i2 = r['ir300'], r['ir250']
    tv = {k: v['bond']['shift'] for k, v in i3['tau_variants'].items() if k in ('1.0', '1.5', '2.0', '3.0', '4.0')}
    csvr = list(csv.DictReader(l for l in open(REPO / 'data/figdata/pbc_charges_ir/ir_b_shifts.csv') if not l.startswith('#')))
    cg = {x['estimator']: (float(x['shift_cm1']), float(x['err_cm1'] or 0)) for x in csvr if x['model'] == 'CGenFF'}
    d = dict(mlmm={k: [i3['main'][k]['shift'], i3['main'][k]['shift_se']] for k in ('peak', 'cent', 'bond')}, cgenff=cg, expt=-19.0,
             dhvap=dict(mlmm=[r['thermo']['dHvap_nvt']['value'], r['thermo']['dHvap_nvt']['se']], cgenff=[7.416, 0.014], expt=7.462),
             gas_runs=[dict(Tvib=g['Tvib'], bond_peak=p) for g, p in zip(i3['gas'], i3['main']['gas_run_bond'])], tmatch=i3['tmatch'], T_liq=i3['liquid']['T'],
             budget=dict(gas=i3['tmatch']['gas_sampling'], liq=i3['main']['bond']['sd_liq'], est=max(tv.values()) - min(tv.values()), temp=i3['tmatch']['correction']), tau_variants_bond_shift=tv,
             shift250=dict(peak=i2['main']['peak']['shift'], cent=i2['main']['cent']['shift'], bond=i2['main']['bond']['shift']))
    json.dump(d, open(OUT / 'd9.json', 'w'), indent=1)
    chk('budget gas sampling', d['budget']['gas'], 0.15, 0.005); chk('budget liquid sampling', d['budget']['liq'], 0.12, 0.005)
    chk('budget estimator range (tau 1-4 ps)', d['budget']['est'], 0.36, 0.005); chk('budget gas T mismatch', d['budget']['temp'], 0.45, 0.005)
    chk('dHvap gap', d['dhvap']['mlmm'][0] - 7.416, 0.41, 0.005); chk('shift gap', abs(d['mlmm']['bond'][0] - d['cgenff']['bond coordinate'][0]), 14.5, 0.05)


if __name__ == '__main__':
    which = sys.argv[1:] or ['refs', 'aco', 'dcm', 'gk']
    for w in which:
        {'refs': refs, 'aco': aco, 'dcm': dcm, 'gk': kirkwood}[w]()
    old = list(csv.reader(open(OUT / 'checks.csv'))) if (OUT / 'checks.csv').exists() and set(which) != {'refs', 'aco', 'dcm', 'gk'} else [['check', 'extract', 'values_dir', 'abs_diff', 'tol', 'status', 'note']]
    keep = [r_ for r_ in old[1:] if r_[0] not in {c[0] for c in CHK}]
    with open(OUT / 'checks.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(old[0]); w.writerows(keep); w.writerows([(c[0], f'{c[1]:.4f}', f'{c[2]:.4f}', f'{c[3]:.4f}', c[4], c[5], c[6]) for c in CHK])
    print('done', time.time() - t0)
