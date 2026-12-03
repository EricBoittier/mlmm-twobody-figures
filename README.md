# mlmm-twobody-figures

Reproducer for every figure (main text and Supporting Information) of the ML/MM two-body liquids manuscript
(DCM, acetone, water/methanol/octanol; karml / CHARMM + JAX-MD). Everything is redrawn **only from saved data in `data/`**:
no MD, no GPU, no cluster paths. Python 3.10+ with `numpy`, `matplotlib`, `pillow` (see `requirements.txt`).

```
pip install -r requirements.txt
python reproduce_all.py        # or: make        -> out/*.pdf (about 40 s)
python tests/smoke_test.py     # or: make smoke  -> clean venv + fresh clone + file-access audit
```

## Layout
- `supplement/supplement.pdf`: data supplement of the manuscript (figures D1-D10, tables D1-D4, run provenance); `supplement.tex` is its source, figures are copied from `out/`.
- `scripts/` figure scripts (the manuscript repo's `make_fig*.py`, with data paths rewritten to `data/` and output to `out/`),
  plus small vendored helpers (`acodcm_helpers.py`, `acodcm_exp_ir.py`); `figstyle.py` is the plotting-style module of the mmml package
  (only matplotlib/numpy are needed); `esp_boot.py` the conformer-bootstrap helper.
- `data/` minimal saved inputs (about 107 MB tracked, of which the v1 figures add 1.5 MB; see "Manuscript v1 figures"). `data/figdata/*` are the small per-panel csv tables (with `MANIFEST.csv` stating the source of each);
  `data/analysis/...`, `data/handoff/...`, `data/training/...` mirror the original analysis directories but contain **only the arrays the plots read**
  (npz keys not used by any figure were dropped; float64 kept; no downsampling except where noted below); `data/renders/` are the POV-Ray renderings (raster).
- `extract/build_data.py` how `data/` was made from the original (cluster-side) directories. Provenance only: it needs those directories and is **not** run by `reproduce_all.py`.
- `extract/fig03_figS_fq_embedded/` provenance (cluster paths as `MLMM_ROOT`/`PAPER` environment variables, not run by `reproduce_all.py`): `build_figdata.py` cut the inputs of Fig. 3 (DMC), S1 (F(Q)) and S2 (embedded shell) out of the original analysis directories on 20 Nov 2026; `embedded_scales.py` computed `embedded_scales.json`; `render_gallery.py` made the POV-Ray renders of Fig. 3.
- `extract/ir_figure/` provenance scripts (steps s1-s5) that produced `data/figdata/ir_redesign/` from stored trajectories, the replica gas runs and the localk results (cluster paths inside; not run by `reproduce_all.py`). Local C=O force constants themselves come from the ML/MM finite-difference job (analysis/ir300_replicas_2026-11-18/scripts/epi), also not rerun.
- `tests/smoke_test.py`, `tests/compare_to_manuscript.py` (optional pixel comparison against the manuscript PDFs).

## Figure table
Numbering follows the order of appearance in `v0.tex` at manuscript commit 5ed4b22 (local, after 54c2425); the LaTeX label is the stable key.
The three rows marked "(v0.tex at a66538f)" were added on 20 Nov 2026 with the numbering of that commit (main 1-8, SI S1-S22, see `figures.tex` there), in which the other figures have also been renumbered (e.g. fig:aco is Fig. 4); `figures.tex` of the manuscript repo is the current number -> script map.
All outputs are `out/<file>.pdf`.

| Fig. | label | file | script | data (under `data/`) | status |
|---|---|---|---|---|---|
| 1 | fig:dcm | fig05_dcm | `make_figs_dcm_aco.py` | figdata/dcm_aco/{dcm_a_density,dcm_b_rdf,dcm_c_B2}.csv; analysis/figure_uq_audit/data/rdf_blocks_{ml,cg}.npz; renders/dcm439_36A_box.png | real; (d) raster render. Optional reference partial-RDF traces from `data/expt_rdf/dcm_{cc,clcl,hcl}.csv` (shipped: RMC/NX digitised from Pothoczki 2010 Fig. 4; see `data/expt_rdf/README.md`); POV-Ray atom-pair pictograms in panel (b) from `data/glyphs/` (`README.md` there) |
| 2 | fig:pbc | fig01_pbc_validation | `make_figs_pbc_charges_ir.py` | figdata/pbc_charges_ir/{pbc_b,pbc_c,pbc_d_*}.csv | (a) schematic drawn in code (not data); (b)-(d) real |
| 3 (v0.tex at a66538f) | fig:dmc | fig03_dmc | `make_fig03_dmc.py` | figdata/dmc_holes/{transfer_path.json,preds_holetest_{pet,repaired}.npz,s9_dmc_zpe_dcm.json,repaired_mono_zpe_runs.json,dmc_conv_table_19Nov.csv}; renders/dmc_holes/*.png (+ render_info.json) | real; DMC hole-repair figure (manuscript commit 8471148, script `figdata/dmc/make_fig_dmc_holes_v2.py` there; panel (d) includes the DCM 1e6-walker dimer D0 = 3.10 kcal/mol). Walker and path-scan pictures in (a), (b) are POV-Ray raster renders shipped as data (render script, cluster paths scrubbed: `extract/fig03_figS_fq_embedded/render_gallery.py`, not run). Pixel-identical to the manuscript PDF (0.000%, 100 dpi) |
| 3 | fig:aco | fig06_acetone | `make_figs_dcm_aco.py` | figdata/dcm_aco/{aco_a_density,aco_c_B2}.csv; analysis/figure_uq_audit/data/rdf_blocks_{ml,cg}.npz; renders/aco379_36A_box.png | real; (d) raster render; optional reference traces from `data/expt_rdf/aco_{cc,oh}.csv` if present (none shipped); atom-pair pictograms prepared in `data/glyphs/`, off unless `FIG_GLYPHS_ACO=1`; Fig. 1(a) shows only pyCHARMM, CGenFF and experiment, the JAX-MD N1 and i-PI engine lines only with `FIG_SHOW_ENGINES=1` |
| 4 | fig:dcmnet | fig09_dcmnet | `make_figs_pbc_charges_ir.py` (+ `make_fig09_farfield.py`) | analysis/dcmnet_rescore/data/{esp_points_distance,esp_points_farfield}.npz, esp_rmse_*.csv; analysis/esp_polarization/data/*; renders/aco_c0_sites.png; analysis/dcmnet_rescore/v2/charges_120.npz (keys Z, R, q_n3_cgenff, p_n3_cgenff only) | real; (a) POV-Ray raster render of acetone conformer 0 with the fine-tuned n=3 sites (the render script `renders/render_aco_c0_sites.py` of the manuscript repo is not shipped: it contains cluster-local paths); the released (QM9) DCMnet is no longer shown |
| 5 | fig:ir | fig07_ir | `make_figs_pbc_charges_ir.py` -> `make_fig07_ir.py` (`main_fig`) | figdata/ir_redesign/{ir_full_spectra.npz,coupling_mlmm.npz,coupling_cgenff.npz,localk_energy_table.csv,ordering_frames_{mlmm,cgenff}.npz,ir_budget.json} (see its MANIFEST.csv) | real. Redesign of 18-19 Nov 2026: (a) full 0-3400 cm-1 IR (ML/MM and CGenFF, liquid vs gas) with the C=O window (a') incl. the 9-replica gas band; (b) per-molecule local C=O shift against the CGenFF-form cohesive energy -E_i/2; (c) shift against Delta H_vap (lambda_eps-scaled ML/MM: no shift simulated); (d) cumulative Kirkwood G_K(r). The old figdata/pbc_charges_ir/ir_a_spectra.csv is no longer read; ir_b_shifts.csv now feeds Fig. S16a. (b) uses a CGenFF-form nonbonded energy evaluated on the ML/MM frames (the ML two-body correction of the hybrid is not included); the shift in (b) is the instantaneous local-mode shift, not the MD peak |
| 6 | fig:mwo | fig06_water_methanol_octanol | `make_fig06_water_methanol_octanol.py` | figdata/mwo_kow_lj/{mwo_*,kowlj_ab_*,kowlj_c_logKow}.csv | schedule, mixing, overlap real; (a) circles: 13-state wet-octanol elec segment (mwo_a_schedule_elecv3_wetoct.csv); (e) 5-frame Delta G and log K_ow +- err_tot from kowlj_ab_chains_elecv3_v2v3.csv / kowlj_c_logKow.csv; (d),(e) schematic parts drawn in code |
| 7 | fig:kowlj | fig07_kow_lj | `make_fig07_simple.py` | figdata/mwo_kow_lj/kowlj_{ab_classical_replicas,ab_chains_elecv3_v2v3,c}*.csv | real; 5 frames, wet-octanol elec v3 (13 states) and v2 (5 states) from kowlj_ab_chains_elecv3_v2v3.csv and kowlj_c_logKow.csv (`scripts/export_kow_elecv3.py`); (b) thick bar SE, thin bar err_tot = SE and mean half fwd/rev difference in quadrature; `make_fig07_simple.py fig7` builds only this figure |
| 9 (30 Nov 2026) | fig:limits | fig10_limits | `make_fig10_limits.py` | figdata/limits/{dhvap_T_scan,throughput}.csv; figdata/mwo_kow_lj/kowlj_e_B2_vs_lambda_eps.csv; analysis/figure_uq_audit/data/manybody_clusters.csv | real; panels (a)-(c) replace SI figures S12 and S13; throughput values from SI Table si:tab:engine |
| S1 (v0.tex at a66538f) | si:fig:fq | figS_fq_overlay | `make_figS_fq_overlay.py` | expt_rdf/dcm_fq_{neutron,xray}.csv (digitised Pothoczki et al. 2010 Fig. 1, method in the file headers); figdata/fq_overlay/{mlmm,cgenff}_nvt_SQ_{neutronCD2Cl2_0.3-10,xray_0.3-16}.csv | real; manuscript commit 2e6fd3d (`analysis/check_items_2026-11-19/compare_fq.py` there). The shipped experimental csv rounds Q to 3 decimals (the original plot read 4): 0.007% differing pixels (single anti-aliasing pixels), otherwise identical; also prints the peak/rms statistics quoted in the text |
| S2 (v0.tex at a66538f) | si:fig:embedded | figS_embedded_shell | `make_figS_embedded_shell.py` | figdata/embedded_shell/{embed_dipoles.npz,embedded_scales.json} | real; manuscript commit 5b15fa4 (`analysis/check_items_2026-11-19/make_embedded_fig.py` there). Panel (b) scales are read from the json (computed by `extract/fig03_figS_fq_embedded/embedded_scales.py` from the per-conformer embedded ESP grids, not shipped). Bar colours kept as published (CGenFF caramel, n=3 teal, n=4 moss; not the ROLE semantics). Pixel-identical (0.000%) |
| S1 | si:fig:data | fig02_data | `make_figs_si.py fig02` | training/acodcm/*/{train,valid}.npz (only `kind`, `r_com`); analysis/parity_report/data/student_vs_teacher_*.npz; analysis/si_figs/data_gen/renders/*.png | real |
| S2 | si:fig:force-parity | figS02_force_parity | `make_figs_si.py S02` | analysis/parity_report/data/student_vs_teacher_*.npz | real |
| S3 | si:fig:rotation | figS03_rotation_maps | `make_figs_si.py S03` | analysis/acodcm_figs/data/scan_*_dimer_{y,z}.npz | real |
| S4 | si:fig:mp2 | figS10_mp2_transfer | `make_figs_si.py S10` | training/acodcm_mp2/results/*.npz; handoff/pbc_mlmm/results/s7/*.npz | real |
| S5 | si:fig:stress | figS04_stress_fd | `make_figs_si.py S04` | handoff/pbc_mlmm/results/s1_raw/pbc_*_pet_{f32,f64}.json | real (one frame per liquid) |
| S-DMC | si:fig:dmc-conv | figS_dmc_convergence | `make_figS_dmc.py` | figdata/dmc/conv_table_final.csv (provenance: figdata/dmc/README.md) | real; DCM population/dt runs pending at snapshot |
| S6 | si:fig:guard | figS05_virial_guard | `make_figs_si.py S05` | handoff/pbc_mlmm/results/s1_raw/viri_forensics_runs.json | real |
| S7, S8 | si:fig:cons, si:fig:cons2 | figS14_conservation_dcm, figS14_conservation_aco | `make_figS14_conservation.py` | analysis/conservation_fp64_v2/data/{inventory.json,series/*.npz} (provenance: its README.md) | real; manuscript `analysis/check_items_2026-11-19/s14_build/make_figS14_v2.py` (CHARMM/MLpot runs + new 64-bit replicas of both engines; JAX-MD dt-bug runs excluded), panels (a-c) restyled 20 Nov with the figstyle repeats convention (repeats, mean, ±1 SD, ±SE, hatched discarded start); also writes the drift table to out/ |
| S15 | (new; number to be assigned) | figS15_ir_ordering | `make_fig07_ir.py --ir-only si` | figdata/ir_redesign/ordering_frames_{mlmm,cgenff}.npz | real; g(r), g1(r), g2(r), antiparallel fraction, G_K(r) of the NVT liquids, SE = 5 time blocks |
| S16 | (new; number to be assigned) | figS16_ir_budget | `make_fig07_ir.py --ir-only budget` | figdata/pbc_charges_ir/ir_b_shifts.csv; figdata/ir_redesign/ir_budget.json | real; shift estimators (formerly Fig. 5b), gas-replica peaks vs T_vib, uncertainty budget |
| S9 | si:fig:engines | fig03_engines | `make_figs_si.py fig03` | analysis/engine_parity/data/sp_*.npz (forces only); analysis/acodcm_store/thermo/dcm_nve_long.npz | **partial**: (b) pressure and (d) speed panels use numbers typed into the script from the SI tables (per-frame pressures and the benchmark logs were not saved); (c) shows the 1 ns CHARMM NVE run only (the JAX-MD NVE curve was withdrawn, see below) |
| S10 | si:fig:cutoff | figS01_cost_cutoff | `make_figs_si.py S01` | analysis/cutoff_cost/frames/npt36_*.npz (energies only) | real (energy differences; timings still TBD in the manuscript) |
| S11 | si:fig:msd | figS06_msd | `make_figs_si.py S06` | analysis/acodcm_store/traj/{dcm,aco}_nvt_long.npz; results/results.json; manifest.json | real |
| S12 | si:fig:rdf | figS07_site_rdfs | `make_figs_si.py S07` | analysis/figure_uq_audit/data/rdf_blocks_{ml,cg}.npz | real |
| S13 | si:fig:ljtune | figS13_lj_tuning | `make_fig07_simple.py` | figdata/mwo_kow_lj/kowlj_{d,e}*.csv | real |
| S14 | si:fig:irfull | figS08_ir_full | `make_figs_si.py S08` | handoff/pbc_mlmm/results/s2_ir_spectra.npz; analysis/acodcm_store/exp_ir/ (NIST JCAMP-DX) | real |
| S15 | si:fig:irwindow | figS09_ir_window | `make_figs_si.py S09` | handoff/pbc_mlmm/figs/s2/fig_s2_window_data.npz | real |
| S16 | si:fig:manybody | figS12_manybody | `make_figs_si.py S12` | analysis/figure_uq_audit/data/manybody_clusters.csv | real |

Not in the manuscript but written/available: `figS11_defects` (made by `make_figs_si.py S11`, panel b is a DUMMY; the section it belongs to was removed from `v0.tex`);
`fig01_partitioning`, `fig04_validation` and `figures/unused/*` of the manuscript repo (superseded, not reproduced here).

## Manuscript v1 figures (3 Dec 2026)
Added alongside the v0 figures above (which are unchanged); every v1 output carries a `_v1` suffix and is listed in `reproduce_all.py` (`JOBS_V1`).
`make v1` builds only these. Their inputs are in `data/figdata/v1_*/` (one `MANIFEST.csv` per directory, same columns as the v0 manifests) and
`data/renders/v1_fig02/`; how they were cut from the cluster-side directories is in `extract/v1/*_build_figdata.py` (provenance only, needs
`MLMM_ROOT`; not run by `reproduce_all.py`). `extract/v1/compute/` keeps the two cluster-side scripts that computed model energies for Figs. 1c and 3b/c
(karml + checkpoints; provenance only). Reference copies: `figures/main/*_v1.pdf` and `figures/si/figS_ncut_*_v1.pdf` of the manuscript repo (commit 135b573).

| v1 Fig. | label | file | script | data (under `data/`) | status |
|---|---|---|---|---|---|
| 1 | fig:pbc | fig01_pbc_validation_v1 | `make_fig01_pbc_validation_v1.py` | v0 tables of Fig. 2 (figdata/pbc_charges_ir, analysis/conservation_fp64_v2) + figdata/v1_fig01/{gate_nve_*.csv, gate_nve_index.csv, scan_rimp2_min.csv, scan_ml_hybrid_dcm.csv} | real; (a) schematic drawn in code; third NVE row = RI-MP2-model stability gates (10 ps NVE, all samples); (c) RI-MP2 scan with the final DCM model's ML/CGenFF/hybrid; acetone ML/hybrid not computed yet (red "[TBD]" label kept as in the manuscript). Pixel-identical (0.000%, 100 dpi) |
| 2 | fig:data | fig02_data_v1 | `make_fig02_data_v1.py` | figdata/v1_fig02/{dimer_rcom_hist,rch_hist,train_counts}.csv; renders/v1_fig02/{dcm,aco}_box_md.png | real; histograms stored as counts on the figure's bin edges (the label npz files are not shipped); (a, d) raster renders. Pixel-identical (0.000%) |
| 3 | fig:holes | fig03_holes_v1 | `make_fig03_holes_v1.py` | figdata/v1_fig03/{stretch_CH,aco_bend_HCHsym,dcm_zpe,pimd_rch_density,pimd_rch_stats,pimd_dissociation}.csv | real; PIMD trajectories reduced to the plotted bead r_CH densities and per-replica centroid maxima. Data identical to the manuscript copy (0.000% differing pixels before the layout fix); right margin 0.985 -> 0.980 so that the last ZPE tick label of (c) ("6600") is no longer clipped at the canvas edge (text-overlap check error), hence 5.7% differing pixels (uniform shift) |
| S (si:fig:ncut) | si:fig:ncut | figS_ncut_1d_v1 | `make_figS_ncut_v1.py` | figdata/v1_figS_ncut/ncut_1d_f32l1t2.csv | real; angle-minimised scan curves (the (R, angle) grids are not shipped). Pixel-identical (0.000%) |
| S (si:fig:ncut) | si:fig:ncut | figS_ncut_bands_v1 | `make_figS_ncut_v1.py` | figdata/v1_figS_ncut/ncut_liquid_bands.csv | real. Pixel-identical (0.000%) |

## Extras (not manuscript figures)
`extras/virial_study/` (private-repo extra, not part of the 23 manuscript figures): the term-by-term atomic vs molecular (centroid) strain-virial study of the ML/MM hybrid energy, acetone and DCM,
with its raw per-frame results, tables, closure tests and six figures. Everything is redrawn from `extras/virial_study/data/` by `python extras/virial_study/plot_virial.py`; `reproduce_all.py` runs it after the manuscript figures
(`out/virial_*.pdf`; reported separately, the 23 manuscript figures are unchanged). Start with `extras/virial_study/README.md`.

| extra fig. | file | script | data (under `extras/virial_study/data/`) | status |
|---|---|---|---|---|
| virial a | virial_a_delta_terms | `extras/virial_study/plot_virial.py` | decomposition_table.csv, terms_per_frame.csv | real (20 frames per liquid) |
| virial b | virial_b_distance_resolved_R | same | bins_R.csv | real |
| virial b2 | virial_b2_distance_resolved_atom_r | same | bins_r.csv | real |
| virial c | virial_c_wR_vs_pair | same | decomposition_table.csv | real |
| virial d | virial_d_pressure_budget | same | decomposition_table.csv | real; kinetic = equipartition and logged atomic value, centroid kinetic not measurable |
| virial e | virial_e_per_pair | same | pairs_{aco,dcm}.npz | real |

Provenance of the extras data (compute script `extras/virial_study/virial_hybrid.py`, cluster paths as environment variables) is in `extras/virial_study/MANIFEST.csv`.

## What cannot be reproduced from saved data (and why)
- Raster POV-Ray renderings (Fig. 1d, 3d, 4a, 7a, S1 a/d in the old numbering of the table above; and the DMC walker/path renders of `fig03_dmc` (a), (b)) are included as saved PNGs; the 3-D box/solute structures were rendered on the cluster and are not regenerated here.
- Schematic elements drawn in code (Fig. 2a, parts of Fig. 6) carry no data.
- Fig. 7: K_ow chain frames 1-9 are still running (frame 0 only is drawn); see `extract/completeness/COMPLETENESS.md`.
- Fig. S9 b and d: hard-coded table values (see table).
- Nothing in this repo reruns the simulations, the QM references or the training; those live in the (not included) analysis directories listed in `data/figdata/*/MANIFEST.csv`.

## Provenance notes
- Per-panel sources (analysis directory or job, relative to the original analysis root) are in `data/figdata/*/MANIFEST.csv`; machine-specific paths have been replaced by `<home>/`.
  Slurm/sciCORE job ids appear there where a panel came from a specific job (ESP reference: jobs 33243802/33243845).
- `data/training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json` is a **snapshot** of a file that running chains keep updating
  (see `data/SNAPSHOT_NOTE.txt`); re-extracting later may add frames to Figs. 6/7.
- Downsampling: only the pre-existing csv tables (e.g. MSD, mixing, NVE-drift series are stored at the stride noted in their MANIFEST rows); the npz arrays are not thinned.
- `S06`, `S10`, `S11` run in one process on purpose: the original analysis module sets global matplotlib rcParams at import, which styles S10 and S11 in the published PDFs; `acodcm_helpers.py` reproduces that side effect.

## Fidelity
Fig. 5 (fig07_ir) was redesigned on 19 Nov 2026 (IR hero + per-molecule link + Delta H_vap + ordering). New pixel reference = fig07_ir.pdf, figS15_ir_ordering.pdf and figS16_ir_budget.pdf as committed in the manuscript repo at ae47c68 (local, 19 Nov 2026); `compare_to_manuscript.py` reports 0.000% differing pixels (80 dpi) for all three against the reproducer output. The pre-redesign Fig. 5 is no longer a reference.
`python tests/compare_to_manuscript.py <manuscript checkout>` rasterises each reproduced PDF and the manuscript's (80 dpi, first page).
The first commit matched `v0.tex` at 853f05a pixel for pixel. Later layout edits (labels moved off the data, colliding ticks and legends separated, the empty CHARMM float64 panel no longer quotes a Slurm id) keep the same numbers and are no longer a pixel match.

## Withdrawn data: JAX-MD NVE/NpT dynamics made with the time-step unit bug
JAX-MD runs made with karml/mmml commit `13880bf90` (and earlier) passed the time step in ps although jax-md works in units of 1/98.2 ps, so each
step advanced 0.0051 fs instead of 0.5 fs (fixed in `f75310ec9`, 11 Oct 2026). The JAX-MD series formerly drawn in Fig. S9c (engine-parity restart run) and in
Fig. S7/S8 (a, d, f; the `jaxmd_*` runs of the conservation inventory) cover only 5-102 fs of physical time and were removed from `data/`, from the scripts and from
the figures. Static parity (forces, pressures) and ms/step timings are unaffected. JAX-MD conservation replicas with the corrected integrator (64-bit, 40-50 ps; ids `new_*_jax_*_dtfix`) are now shown in Fig. S7/S8 (a, d) from `data/analysis/conservation_fp64_v2/`.

## Text-overlap check
`python tests/check_text_overlap.py [fig05_dcm ...]` re-runs the figure scripts, intercepts every `savefig` and checks the extents of all text, legends and pictograms (errors: text/text, text/legend, pictogram over text or data, outside the canvas, text running out of its axes; warnings: text over data curves). `make smoke` runs it for Fig. 1 and Fig. 3 (must be error-free).

## Sync with the manuscript repo, 19 Nov 2026 (evening)
Scripts (`make_fig07_ir.py`, `make_fig09_farfield.py`, `make_figs_dcm_aco.py`, `make_figs_pbc_charges_ir.py`), `figstyle.py`, the lambda_eps = 1.175 / rho = 1.273 B2 and Delta H_vap tables
(`figdata/dcm_aco/dcm_c_B2.csv`, `figdata/mwo_kow_lj/kowlj_{d_dcm_dHvap_T,e_B2_vs_lambda_eps}.csv`) and the Fig. 4(a) render were synced to manuscript commit e62a0ab (local, 19 Nov 2026, 21:22; only committed, clean files were copied).
`python reproduce_all.py` then gives 25/25 figures and 6/6 extras; `tests/compare_to_manuscript.py` against `figures/main` of that commit reports all figures at 0.000% differing pixels
except fig09_dcmnet (0.022%, below the 0.1% flag). The manuscript's `fig01_partitioning` and `fig04_validation` are superseded and not reproduced.
`make_figs_si.py` and `make_fig06_*` did not change in the manuscript repo since the previous sync. Fig. 4 may still be revised by the manuscript authors; re-sync before relying on it.
