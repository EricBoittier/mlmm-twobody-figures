"""One-off CPU evaluation (float64) of the six final acetone checkpoints on the stored RI-MP2 relaxed
C-H / C-C scans. Needs the checkpoints (env H = metatomic-runs root, KARML_SCRIPTS = training scripts dir
containing karml on the path); writes data/figdata/supp_probes/aco_scans_six.csv.
Method follows analysis/tbd_fill_2026-12-11/dmc/scripts/h2path_eval.py (same labels, same energy zero)."""
import os, sys, csv
from pathlib import Path
import numpy as np
H = Path(os.environ["H"]); TR = H/"training/acodcm_mp2_scaling"; HT = H/"training/acodcm_mp2/hole_tl"
sys.path.insert(0, os.environ.get("KARML_SCRIPTS", str(TR/"scripts")))
from karml.generate.sample.model_energy import load_physnet_energy, call_batched
KC = 23.060548
a = np.load(HT/"aco_labels/aco_scan_labels.npz", allow_pickle=True)
tag = np.array([str(t) for t in a['tag']]); Za = a['Z'][0]
ref = np.asarray(a['E'], float)*KC
rows = []
for c in sorted(TR.glob("runs/prod_final_aco_*/*_best.json")):
    name = c.parent.name.split("aco_")[1].replace("_lr5e-4_600k", "")
    E, _ = call_batched(load_physnet_energy(c, Za), a['R'])
    for grp in sorted({t.rsplit('_', 1)[0] for t in tag}):
        k = np.where([t.startswith(grp+'_') for t in tag])[0]; k = k[np.argsort(a['scan_target_A'][k])]
        for j in k:
            rows.append(dict(ckpt=name, group=grp, target_A=float(a['scan_target_A'][j]),
                             ref_kcal=float(ref[j]-ref[k[0]]), ml_kcal=float((E[j]-E[k[0]])*KC)))
    print(name, flush=True)
out = Path(__file__).resolve().parent.parent/"data/figdata/supp_probes/aco_scans_six.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
