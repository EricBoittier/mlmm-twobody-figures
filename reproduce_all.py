#!/usr/bin/env python
"""Reproduce every manuscript figure from the saved data in data/ (no MD, no GPU, no cluster access).
Usage: python reproduce_all.py [--out DIR-unused]   -> writes PDFs to out/ and checks that each expected file exists."""
import subprocess, sys, os, time
from pathlib import Path
REPO = Path(__file__).resolve().parent
JOBS = [  # script, args
    ("make_figs_pbc_charges_ir.py", []), ("make_figs_dcm_aco.py", []), ("make_fig06_water_methanol_octanol.py", []),
    ("make_fig07_simple.py", []), ("make_figS14_conservation.py", []), ("make_figS_dmc.py", []),
    ("make_fig10_limits.py", []), ("make_figS_structure.py", []), ("make_fig03_dmc.py", []), ("make_figS_fq_overlay.py", []), ("make_figS_embedded_shell.py", []),   # Fig. 3 (DMC hole repair), SI F(Q) overlay, SI embedded shell
    ("make_fig07_ir.py", ["--ir-only", "si,budget"]),     # SI Figs S15 (ordering) and S16 (shift estimators, replica spread, budget); Fig. 5 itself comes from make_figs_pbc_charges_ir.py
]
# SI figures: one process per figure, except S06+S10+S11 which share a process. S06 imports acodcm_helpers, whose rcParams side effect
# (inherited from the original analysis module) also styles S10 and S11 in the published PDFs; the other SI figures are unaffected.
JOBS += [("make_figs_si.py", a) for a in (["fig02"], ["S01"], ["S02"], ["S03"], ["S04"], ["S05"], ["S06", "S10", "S11"], ["S07"], ["S08"], ["S09"], ["S12"], ["fig03"])]
# Manuscript v1 (3 Dec 2026): figures added alongside v0 with _v1 names (data under data/figdata/v1_*; see the v1 table in README.md)
JOBS_V1 = [("make_fig01_pbc_validation_v1.py", []), ("make_fig02_data_v1.py", []), ("make_fig03_holes_v1.py", []), ("make_figS_ncut_v1.py", []),
           ("make_fig05_dcm_v1.py", []), ("make_fig06_acetone_v1.py", []), ("make_fig07_ir_v1.py", []),      # fig07_ir_v1, figD8_ir_full_v1, figD9_ir_budget_v1
           ("make_figD_accuracy_v1.py", []), ("make_figD6_msd_v1.py", []), ("make_figD7_fq_v1.py", []),
           ("make_figS_structure_v1.py", []), ("make_figS_threebody_v1.py", [])]
# Also needed by v1 (already in JOBS above): make_figs_pbc_charges_ir.py (fig09_dcmnet), make_figS_dmc.py (figS_dmc_convergence_v1), make_fig10_limits.py (fig10_limits_v1), make_figS_embedded_shell.py
JOBS += JOBS_V1
# Data supplement: final-model figures, and v0 versions of two figures whose standard scripts now draw v1
JOBS += [("make_figs_numerics_supp.py", []), ("make_figs_probes_supp.py", []), ("make_fig10_limits_v0_supp.py", []), ("make_figS_dmc_v0_supp.py", [])]
EXPECTED = """fig01_pbc_validation fig02_data fig03_engines fig05_dcm fig06_acetone fig06_water_methanol_octanol fig07_ir
fig07_kow_lj fig09_dcmnet figS01_cost_cutoff figS02_force_parity figS03_rotation_maps figS04_stress_fd figS05_virial_guard
figS06_msd figS07_site_rdfs figS08_ir_full figS09_ir_window figS10_mp2_transfer figS12_manybody figS13_lj_tuning
figS14_conservation_aco figS14_conservation_dcm figS15_ir_ordering figS16_ir_budget
fig03_dmc figS_fq_overlay figS_embedded_shell fig10_limits figS_structure""".split()   # figS11_defects is also written but is not in the manuscript
EXPECTED += """fig01_pbc_validation_v1 fig02_data_v1 fig03_holes_v1 figS_ncut_1d_v1 figS_ncut_bands_v1 fig05_dcm_v1 fig06_acetone_v1 fig07_ir_v1 figD8_ir_full_v1 figD9_ir_budget_v1
    figD1_eint_parity_v1 figD2_force_parity_v1 figD3_rotation_maps_v1 figD6_msd_v1 figD7_fq_v1 figS_structure_v1 figS_threebody_v1 figS_dmc_convergence_v1 fig10_limits_v1 figS_embedded_shell_v1""".split()   # manuscript v1

EXPECTED += "supp_numerics_stress supp_numerics_engines supp_numerics_nve figP1_defect_paths_supp figP2_aco_dimer_scan_supp fig10_limits_v0 figS_dmc_convergence_v0".split()   # data supplement

# Extras (NOT manuscript figures): the virial study (atomic vs molecular strain derivative of the ML/MM energy), drawn from extras/virial_study/data/ only.
EXTRAS = [("extras/virial_study/plot_virial.py", [])]
EXTRAS_EXPECTED = "virial_a_delta_terms virial_b_distance_resolved_R virial_b2_distance_resolved_atom_r virial_c_wR_vs_pair virial_d_pressure_budget virial_e_per_pair".split()

def main():
    out = REPO / "out"; out.mkdir(exist_ok=True)
    for f in out.glob("*.pdf"): f.unlink()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    for script, args in JOBS:
        t = time.time()
        r = subprocess.run([sys.executable, str(REPO / "scripts" / script)] + args, cwd=REPO, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / (script[:-3] + ("_" + args[0] if args else "") + ".log")).write_text(r.stdout)
        print(f"{script:42s} {" ".join(args):5s} exit {r.returncode}  {time.time()-t:5.1f} s")
        if r.returncode: print(r.stdout[-2000:])
    for script, args in EXTRAS:
        t = time.time()
        r = subprocess.run([sys.executable, str(REPO / script)] + args, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / (Path(script).stem + ".log")).write_text(r.stdout)
        print(f"{script:42s} exit {r.returncode}  {time.time()-t:5.1f} s  (extras)")
        if r.returncode: print(r.stdout[-2000:])
    missing = [n for n in EXPECTED if not (out / (n + ".pdf")).is_file() or (out / (n + ".pdf")).stat().st_size < 1000]
    print(f"{len(EXPECTED) - len(missing)}/{len(EXPECTED)} figures present in out/")
    missing_x = [n for n in EXTRAS_EXPECTED if not (out / (n + ".pdf")).is_file() or (out / (n + ".pdf")).stat().st_size < 1000]
    print(f"{len(EXTRAS_EXPECTED) - len(missing_x)}/{len(EXTRAS_EXPECTED)} extras figures present in out/")
    if missing or missing_x:
        print("MISSING:", " ".join(missing + missing_x)); sys.exit(1)

if __name__ == "__main__":
    main()
