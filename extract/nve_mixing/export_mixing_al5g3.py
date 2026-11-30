"""Append the three 1.5 ns ML/MM slab-mixing runs of the K_ow student (wmo_ft3_al5g3) to figdata/mwo_kow_lj/mwo_c_mixing_At.csv.
Provenance only (cluster path inside): source = analysis/mixing_rerun_22Nov/results_al5g3.json (scripts/analyse_rerun.py); idempotent."""
import json, os
from pathlib import Path
SRC = Path(os.environ['MLMM_ROOT'] + '/analysis/mixing_rerun_22Nov/results_al5g3.json')
CSV = Path(__file__).resolve().parent.parent.parent / 'data/figdata/mwo_kow_lj/mwo_c_mixing_At.csv'
LAB = 'ML/MM Kow student'
keep = [l for l in CSV.read_text().splitlines() if f',{LAB},' not in l]
for r in json.load(open(SRC)):
    assert r['finished'] and abs(r['t_end_ps'] - 1500) < 2, r['run']
    keep += [f"{r['run']},{LAB},a,{t:.2f},{a:.5f},finished" for t, a in zip(r['t'], r['A'])]
CSV.write_text('\n'.join(keep) + '\n')
print(len(keep), 'rows')
