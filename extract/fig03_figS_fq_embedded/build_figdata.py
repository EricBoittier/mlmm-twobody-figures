"""Provenance only (NOT run by reproduce_all.py): how the small inputs of Fig. 3 (fig03_dmc), Fig. S1 (figS_fq_overlay)
and Fig. S2 (figS_embedded_shell) were cut out of the original analysis directories (20 Nov 2026).
Needs those directories: MLMM_ROOT = root of the original analysis tree (holds analysis/, handoff/, training/), PAPER = manuscript checkout.

  fig03_dmc            <- training/acodcm_mp2/hole_tl/results/{eval_o1c150_lr5e-4.json, preds_holetest_*.npz},
                          handoff/pbc_mlmm_2026-09-26/results/s9_dmc.json, training/acodcm_mp2/dmc/runs/dcm/mono*/.../result.json,
                          <paper>/analysis/push_prep_2026-11-19/dmc_conv_table_19Nov.csv,
                          analysis/draft_figs_2026-11-19/dmc/work/{render_info.json, renders/*.png}   (POV-Ray, render_gallery.py)
  figS_fq_overlay      <- analysis/dcm_partial_rdf/csv/{mlmm,cgenff}_nvt_SQ_{neutronCD2Cl2_0.3-10,xray_0.3-16}.csv (columns Q_invA, S_total_minus1)
                          experiment: data/expt_rdf/dcm_fq_{neutron,xray}.csv (digitised, see the header of those files)
  figS_embedded_shell  <- analysis/dcmnet_rescore/v2/embed_summary.npz (keys mug, mue only),
                          <paper>/analysis/check_items_2026-11-19/embedded_scales.json (made by embedded_scales.py in this directory)
"""
import csv, json, os, shutil
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["MLMM_ROOT"])
PAPER = Path(os.environ["PAPER"])
REPO = Path(__file__).resolve().parents[2]
TL = ROOT / "training/acodcm_mp2"

# ---------------- fig03_dmc ----------------
D = REPO / "data/figdata/dmc_holes"; D.mkdir(parents=True, exist_ok=True)
ev = json.load(open(TL / "hole_tl/results/eval_o1c150_lr5e-4.json"))
json.dump({"transfer_path": ev["transfer_path"]}, open(D / "transfer_path.json", "w"), indent=1)
for tag, src in (("pet", "preds_holetest_pet.npz"), ("repaired", "preds_holetest_hole_transfer_o1c150_lr5e-4.npz")):
    p = np.load(TL / "hole_tl/results" / src, allow_pickle=True)
    np.savez(D / f"preds_holetest_{tag}.npz", **{k: p[k] for k in ("E", "E_ref", "group", "name")})   # forces F dropped
s9 = json.load(open(ROOT / "handoff/pbc_mlmm_2026-09-26/results/s9_dmc.json"))
json.dump({"zpe": {"dcm": s9["zpe"]["dcm"]}}, open(D / "s9_dmc_zpe_dcm.json", "w"), indent=1)
runs = TL / "dmc/runs/dcm"
rep = {}
for p in sorted(runs.glob("mono/hole_transfer_o1c150_lr5e-4_dt5_s*/result.json")) + [runs / "mono_w/hole_transfer_o1c150_lr5e-4_w20k_dt5_s0/result.json"]:
    r = json.load(open(p))
    rep[f"{p.parent.parent.name}/{p.parent.name}"] = {k: r[k] for k in ("zpe_cm", "zpe_block_se_cm", "nwalk", "dt", "seed", "n_holes")}
json.dump(rep, open(D / "repaired_mono_zpe_runs.json", "w"), indent=1)
shutil.copy(PAPER / "analysis/push_prep_2026-11-19/dmc_conv_table_19Nov.csv", D / "dmc_conv_table_19Nov.csv")
W = ROOT / "analysis/draft_figs_2026-11-19/dmc/work"
R = REPO / "data/renders/dmc_holes"; R.mkdir(parents=True, exist_ok=True)
info = json.load(open(W / "render_info.json"))
for k in info: info[k].pop("png", None)                                   # drop absolute cluster paths
json.dump(info, open(R / "render_info.json", "w"), indent=1)
for png in sorted((W / "renders").glob("*.png")):
    shutil.copy(png, R / png.name)

# ---------------- figS_fq_overlay ----------------
F = REPO / "data/figdata/fq_overlay"; F.mkdir(parents=True, exist_ok=True)
H = ROOT / "analysis/dcm_partial_rdf/csv"
for k in ("mlmm_nvt", "cgenff_nvt"):
    for tag in ("neutronCD2Cl2_0.3-10", "xray_0.3-16"):
        rows = list(csv.DictReader(open(H / f"{k}_SQ_{tag}.csv")))
        with open(F / f"{k}_SQ_{tag}.csv", "w") as fh:
            fh.write("Q_invA,S_total_minus1\n")
            for r in rows: fh.write(f"{r['Q_invA']},{r['S_total_minus1']}\n")

# ---------------- figS_embedded_shell ----------------
E = REPO / "data/figdata/embedded_shell"; E.mkdir(parents=True, exist_ok=True)
S = np.load(ROOT / "analysis/dcmnet_rescore/v2/embed_summary.npz")
np.savez(E / "embed_dipoles.npz", mug=S["mug"], mue=S["mue"])        # gas / embedded QM dipoles (D), 120 conformers
shutil.copy(PAPER / "analysis/check_items_2026-11-19/embedded_scales.json", E / "embedded_scales.json")
print("done")
