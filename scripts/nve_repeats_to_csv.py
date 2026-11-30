"""Fold the 1 ns NVE repeats (Fig. 1(b) top) into figdata.

  python3 scripts/nve_repeats_to_csv.py --sync                 # (re)write every run listed in the manifest (partial runs too)
  python3 scripts/nve_repeats_to_csv.py <run_dir> <dcm|aco> <rk> [--engine CHARMM/MLpot] [--start "..."] [--allow-short]

Manifest = /mmhome/boittier/home/metatomic-runs/analysis/nve_1ns_repeats/manifest.json: the production repeats that count
(failed / screening runs are never listed, so they can never produce a figure CSV). For each entry this reads <run_dir>/run.log
(CHARMM DYNA> prints; parser = acodcm_store/build_store.py:parse_thermo, the parser of the original 1 ns runs), keeps the NVE stage,
and writes data/figdata/pbc_charges_ir/pbc_c_nve_drift_rep_<mol>_<rk>.csv with the SAME columns and stride as
pbc_c_nve_drift.csv (liquid,t_ns,dE_per_mol_kcal,T_K; [E(t)-E(0)]/N; 0.75 ps rows). The header records engine, run, start,
t_end and complete=0/1. --sync only rewrites a CSV when run.log is newer than it.
make_figs_pbc_charges_ir.py calls sync() itself (when the run directory is reachable) and globs pbc_c_nve_drift_rep_*.csv.
JAX-MD runs (.h5) are not handled here: write the same columns and set '# engine=JAX-MD' in the header."""
import sys, argparse, json, os
from pathlib import Path
import numpy as np

RUNROOT = Path('/mmhome/boittier/home/metatomic-runs/analysis/nve_1ns_repeats')
MANIFEST = RUNROOT / 'manifest.json'
STORE = '/mmhome/boittier/home/metatomic-runs/analysis/acodcm_store'
OUTDIR = Path(__file__).resolve().parent.parent / 'data/figdata/pbc_charges_ir'
NMOL = {'dcm': 308, 'aco': 266}; LIQ = {'dcm': 'DCM', 'aco': 'acetone'}


def write_csv(run_dir, mol, rk, engine='CHARMM/MLpot', start='', out=None, allow_short=False, quiet=False):
    sys.path.insert(0, STORE)
    from build_store import parse_thermo
    N = NMOL[mol]
    d = parse_thermo(Path(run_dir) / 'run.log')
    if len(d.get('t_ps', [])) < 2:
        return None
    st = d['stage']; m = np.array([s in ('', 'NVE') for s in st]) if len(set(st)) > 1 else np.ones(len(st), bool)
    t = d['t_ps'][m]; E = d['Etot'][m]; T = d['T'][m]
    if not np.all(np.isfinite(E)):
        raise ValueError(f'{run_dir}: non-finite Etot')
    dt = float(np.median(np.diff(t))); stride = max(1, int(round(0.75 / dt)))
    complete = t[-1] >= 999.0
    if not complete and not allow_short:
        sys.exit(f'run only {t[-1]:.1f} ps long; pass --allow-short to write anyway')
    idx = np.arange(0, len(t), stride)
    out = Path(out) if out else OUTDIR / f'pbc_c_nve_drift_rep_{mol}_{rk}.csv'
    tmp = out.with_suffix('.csv.tmp')
    with open(tmp, 'w') as f:
        f.write(f'# engine={engine}; run={rk}; start={start}; t_end_ps={t[-1]:.2f}; complete={int(complete)}; '
                f'src={Path(run_dir).resolve()}/run.log; [Etot(t)-Etot(0)]/n_mol (kcal/mol per molecule; n_mol={N}); NVE dt=0.5 fs; '
                f'stride-{stride} downsample of {len(t)} samples; instantaneous T (K).\n')
        f.write('liquid,t_ns,dE_per_mol_kcal,T_K\n')
        for i in idx:
            f.write(f'{LIQ[mol]},{t[i] / 1000:.6g},{(E[i] - E[0]) / N:.9g},{T[i]:.8g}\n')
    os.replace(tmp, out)
    if not quiet:
        print(f'  {run_dir}: {len(t)} samples, dt {dt} ps, t_end {t[-1]:.2f} ps -> {out.name} ({len(idx)} rows, complete={int(complete)})')
    return out


def sync(manifest=MANIFEST, quiet=False):
    """(Re)write the CSV of every manifest run whose run.log is newer than its CSV. Returns the list of CSVs."""
    if not Path(manifest).exists():
        return []
    outs = []
    for e in json.load(open(manifest))['runs']:
        log = Path(e['run_dir']) / 'run.log'
        out = OUTDIR / f"pbc_c_nve_drift_rep_{e['mol']}_{e['rk']}.csv"
        if not log.exists():
            continue
        if out.exists() and out.stat().st_mtime >= log.stat().st_mtime:
            outs.append(out); continue
        o = write_csv(e['run_dir'], e['mol'], e['rk'], e.get('engine', 'CHARMM/MLpot'), e.get('start', ''), out=out,
                      allow_short=True, quiet=quiet)
        if o:
            outs.append(o)
    return outs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', nargs='?'); ap.add_argument('mol', nargs='?', choices=['dcm', 'aco']); ap.add_argument('rk', nargs='?')
    ap.add_argument('--sync', action='store_true', help='(re)write every run in the manifest')
    ap.add_argument('--engine', default='CHARMM/MLpot')
    ap.add_argument('--start', default='')
    ap.add_argument('--out', default=None, help='override output path (testing)')
    ap.add_argument('--allow-short', action='store_true', help='write even if the run is shorter than 1000 ps')
    a = ap.parse_args()
    if a.sync:
        print('\n'.join(str(o) for o in sync()))
    else:
        write_csv(a.run_dir, a.mol, a.rk, a.engine, a.start, a.out, a.allow_short)
