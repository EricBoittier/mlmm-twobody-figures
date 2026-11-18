"""Provenance script, NOT run by reproduce_all.py: builds data/ from the original analysis directories.

Usage (author's machine only):  MR=<analysis root> MS=<manuscript repo> python extract/build_data.py
It copies small files unchanged and writes npz files containing only the arrays that the figure scripts read
(np.savez_compressed; float64 kept, no downsampling). Everything under data/ is the output of this script.
"""
import os, re, sys, shutil, numpy as np
# source (relative to $MR = analysis root, or $MS = manuscript repo), destination under data/, npz keys kept (None = copy file unchanged)
FILEMAP = [
    ('$MS/figdata/dcm_aco/aco_a_density.csv', 'data/figdata/dcm_aco/aco_a_density.csv', None),
    ('$MS/figdata/dcm_aco/aco_c_B2.csv', 'data/figdata/dcm_aco/aco_c_B2.csv', None),
    ('$MS/figdata/dcm_aco/dcm_a_density.csv', 'data/figdata/dcm_aco/dcm_a_density.csv', None),
    ('$MS/figdata/dcm_aco/dcm_b_rdf.csv', 'data/figdata/dcm_aco/dcm_b_rdf.csv', None),
    ('$MS/figdata/dcm_aco/dcm_c_B2.csv', 'data/figdata/dcm_aco/dcm_c_B2.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_ab_chains_frame0.csv', 'data/figdata/mwo_kow_lj/kowlj_ab_chains_frame0.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_ab_chains_frames1to4_dummy.csv', 'data/figdata/mwo_kow_lj/kowlj_ab_chains_frames1to4_dummy.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_ab_classical_replicas.csv', 'data/figdata/mwo_kow_lj/kowlj_ab_classical_replicas.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_c_logKow.csv', 'data/figdata/mwo_kow_lj/kowlj_c_logKow.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_d_dcm_dHvap_T.csv', 'data/figdata/mwo_kow_lj/kowlj_d_dcm_dHvap_T.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_d_dcm_dHvap_T_se.csv', 'data/figdata/mwo_kow_lj/kowlj_d_dcm_dHvap_T_se.csv', None),
    ('$MS/figdata/mwo_kow_lj/kowlj_e_B2_vs_lambda_eps.csv', 'data/figdata/mwo_kow_lj/kowlj_e_B2_vs_lambda_eps.csv', None),
    ('$MS/figdata/mwo_kow_lj/mwo_a_schedule_v2.csv', 'data/figdata/mwo_kow_lj/mwo_a_schedule_v2.csv', None),
    ('$MS/figdata/mwo_kow_lj/mwo_b_dGsolv_dHvap.csv', 'data/figdata/mwo_kow_lj/mwo_b_dGsolv_dHvap.csv', None),
    ('$MS/figdata/mwo_kow_lj/mwo_c_mixing_At.csv', 'data/figdata/mwo_kow_lj/mwo_c_mixing_At.csv', None),
    ('$MS/figdata/mwo_kow_lj/mwo_f_overlap_water_fwd.csv', 'data/figdata/mwo_kow_lj/mwo_f_overlap_water_fwd.csv', None),
    ('$MS/figdata/pbc_charges_ir/ir_a_spectra.csv', 'data/figdata/pbc_charges_ir/ir_a_spectra.csv', None),
    ('$MS/figdata/pbc_charges_ir/ir_b_shifts.csv', 'data/figdata/pbc_charges_ir/ir_b_shifts.csv', None),
    ('$MS/figdata/pbc_charges_ir/pbc_b_image_invariance.csv', 'data/figdata/pbc_charges_ir/pbc_b_image_invariance.csv', None),
    ('$MS/figdata/pbc_charges_ir/pbc_c_nve_drift.csv', 'data/figdata/pbc_charges_ir/pbc_c_nve_drift.csv', None),
    ('$MS/figdata/pbc_charges_ir/pbc_d_dimer_scan_cgenff_hybrid.csv', 'data/figdata/pbc_charges_ir/pbc_d_dimer_scan_cgenff_hybrid.csv', None),
    ('$MS/figdata/pbc_charges_ir/pbc_d_dimer_scan_ref_ml.csv', 'data/figdata/pbc_charges_ir/pbc_d_dimer_scan_ref_ml.csv', None),
    ('$MS/renders/aco379_36A_box.json', 'data/renders/aco379_36A_box.json', None),
    ('$MS/renders/aco379_36A_box.png', 'data/renders/aco379_36A_box.png', None),
    ('$MS/renders/aco_dcmnet_sites.png', 'data/renders/aco_dcmnet_sites.png', None),
    ('$MS/renders/dcm439_36A_box.json', 'data/renders/dcm439_36A_box.json', None),
    ('$MS/renders/dcm439_36A_box.png', 'data/renders/dcm439_36A_box.png', None),
    ('$MS/renders/octanol_kow_inset_meoh.png', 'data/renders/octanol_kow_inset_meoh.png', None),
    ('$MR/analysis/acodcm_figs/data/scan_aco_dimer_y.npz', 'data/analysis/acodcm_figs/data/scan_aco_dimer_y.npz', ['E_pet_omol_l', 'E_student', 'R_com', 'angle_deg', 'min_intermolecular_distance']),
    ('$MR/analysis/acodcm_figs/data/scan_aco_dimer_z.npz', 'data/analysis/acodcm_figs/data/scan_aco_dimer_z.npz', ['E_pet_omol_l', 'E_student', 'min_intermolecular_distance']),
    ('$MR/analysis/acodcm_figs/data/scan_dcm_dimer_y.npz', 'data/analysis/acodcm_figs/data/scan_dcm_dimer_y.npz', ['E_pet_omol_l', 'E_student', 'R_com', 'angle_deg', 'min_intermolecular_distance']),
    ('$MR/analysis/acodcm_figs/data/scan_dcm_dimer_z.npz', 'data/analysis/acodcm_figs/data/scan_dcm_dimer_z.npz', ['E_pet_omol_l', 'E_student', 'min_intermolecular_distance']),
    ('$MR/analysis/acodcm_store/exp_ir/C67641_IR_3.jdx', 'data/analysis/acodcm_store/exp_ir/C67641_IR_3.jdx', None),
    ('$MR/analysis/acodcm_store/exp_ir/C75092_IR_2.jdx', 'data/analysis/acodcm_store/exp_ir/C75092_IR_2.jdx', None),
    ('$MR/analysis/acodcm_store/exp_ir/selection.json', 'data/analysis/acodcm_store/exp_ir/selection.json', None),
    ('$MR/analysis/acodcm_store/manifest.json', 'data/analysis/acodcm_store/manifest.json', None),
    ('$MR/analysis/acodcm_store/results/results.json', 'data/analysis/acodcm_store/results/results.json', None),
    ('$MR/analysis/acodcm_store/thermo/dcm_nve_long.npz', 'data/analysis/acodcm_store/thermo/dcm_nve_long.npz', ['Etot', 't_ps']),
    ('$MR/analysis/acodcm_store/traj/aco_nvt_long.npz', 'data/analysis/acodcm_store/traj/aco_nvt_long.npz', ['*ALL*', 'box', 'charges', 'masses', 'names', 'pos', 'resid', 'sources', 't_ps', 'types']),
    ('$MR/analysis/acodcm_store/traj/dcm_nvt_long.npz', 'data/analysis/acodcm_store/traj/dcm_nvt_long.npz', ['*ALL*', 'box', 'charges', 'masses', 'names', 'pos', 'resid', 'sources', 't_ps', 'types']),
    ('$MR/analysis/conservation_fp64/data/inventory.json', 'data/analysis/conservation_fp64/data/inventory.json', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_bench_nve_r1.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_bench_nve_r1.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_bench_nve_warm.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_bench_nve_warm.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_ir2_nve_105ps.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_ir2_nve_105ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_ir300_nve_105ps_v1.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_ir300_nve_105ps_v1.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_ir300_nve_105ps_v2.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_ir300_nve_105ps_v2.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_charmm_long_nve_1ns.npz', 'data/analysis/conservation_fp64/data/series/aco_charmm_long_nve_1ns.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_bench1_f64_0.5ps.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_bench1_f64_0.5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_bench1_f64_2.5ps.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_bench1_f64_2.5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_r1.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_r1.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_r2.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_r2.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_warm.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_bench_f64_warm.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/aco_jaxmd_robust_f32_5ps.npz', 'data/analysis/conservation_fp64/data/series/aco_jaxmd_robust_f32_5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_charmm_bench_nve_r1.npz', 'data/analysis/conservation_fp64/data/series/dcm_charmm_bench_nve_r1.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_charmm_bench_nve_warm.npz', 'data/analysis/conservation_fp64/data/series/dcm_charmm_bench_nve_warm.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_charmm_ir2_nve_105ps.npz', 'data/analysis/conservation_fp64/data/series/dcm_charmm_ir2_nve_105ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_charmm_long_nve_1ns.npz', 'data/analysis/conservation_fp64/data/series/dcm_charmm_long_nve_1ns.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_bench1_f64_0.5ps.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_bench1_f64_0.5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_bench1_f64_2.5ps.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_bench1_f64_2.5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_bench_f64_r1.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_bench_f64_r1.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_bench_f64_warm.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_bench_f64_warm.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_parity_f64_0.5ps.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_parity_f64_0.5ps.npz', None),
    ('$MR/analysis/conservation_fp64/data/series/dcm_jaxmd_robust_f32_5ps.npz', 'data/analysis/conservation_fp64/data/series/dcm_jaxmd_robust_f32_5ps.npz', None),
    ('$MR/analysis/cutoff_cost/frames/npt36_aco_rh6_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_aco_rh6_mm9.npz', ['E']),
    ('$MR/analysis/cutoff_cost/frames/npt36_aco_rh7_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_aco_rh7_mm9.npz', ['E']),
    ('$MR/analysis/cutoff_cost/frames/npt36_aco_rh8_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_aco_rh8_mm9.npz', ['E', 'meta']),
    ('$MR/analysis/cutoff_cost/frames/npt36_dcm_rh6_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_dcm_rh6_mm9.npz', ['E']),
    ('$MR/analysis/cutoff_cost/frames/npt36_dcm_rh7_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_dcm_rh7_mm9.npz', ['E']),
    ('$MR/analysis/cutoff_cost/frames/npt36_dcm_rh8_mm9.npz', 'data/analysis/cutoff_cost/frames/npt36_dcm_rh8_mm9.npz', ['E', 'meta']),
    ('$MR/analysis/dcmnet_rescore/data/esp_points_distance.npz', 'data/analysis/dcmnet_rescore/data/esp_points_distance.npz', ['V_fixed', 'V_ft3', 'V_ft4', 'V_qm', 'V_released3', 'conf', 'd_atom']),
    ('$MR/analysis/dcmnet_rescore/data/esp_points_farfield.npz', 'data/analysis/dcmnet_rescore/data/esp_points_farfield.npz', ['V_dip_qm', 'V_fixed', 'V_n3_cgenff', 'V_n4_qm', 'V_qm', 'V_released_n3', 'conf', 'd_atom', 'models', 'r_com']),
    ('$MR/analysis/dcmnet_rescore/data/esp_rmse_finetuned.csv', 'data/analysis/dcmnet_rescore/data/esp_rmse_finetuned.csv', None),
    ('$MR/analysis/dcmnet_rescore/data/esp_rmse_per_conformer.csv', 'data/analysis/dcmnet_rescore/data/esp_rmse_per_conformer.csv', None),
    ('$MR/analysis/engine_parity/data/sp_aco_f32_charmm_callback.npz', 'data/analysis/engine_parity/data/sp_aco_f32_charmm_callback.npz', ['F_charmm']),
    ('$MR/analysis/engine_parity/data/sp_aco_f32_jaxmd_ase.npz', 'data/analysis/engine_parity/data/sp_aco_f32_jaxmd_ase.npz', ['F_jaxmd']),
    ('$MR/analysis/engine_parity/data/sp_aco_f64_charmm_callback.npz', 'data/analysis/engine_parity/data/sp_aco_f64_charmm_callback.npz', ['F_charmm']),
    ('$MR/analysis/engine_parity/data/sp_aco_f64_jaxmd_ase.npz', 'data/analysis/engine_parity/data/sp_aco_f64_jaxmd_ase.npz', ['F_jaxmd']),
    ('$MR/analysis/engine_parity/data/sp_dcm_f32_charmm_callback.npz', 'data/analysis/engine_parity/data/sp_dcm_f32_charmm_callback.npz', ['F_charmm']),
    ('$MR/analysis/engine_parity/data/sp_dcm_f32_jaxmd_ase.npz', 'data/analysis/engine_parity/data/sp_dcm_f32_jaxmd_ase.npz', ['F_jaxmd']),
    ('$MR/analysis/engine_parity/data/sp_dcm_f64_charmm_callback.npz', 'data/analysis/engine_parity/data/sp_dcm_f64_charmm_callback.npz', ['F_charmm']),
    ('$MR/analysis/engine_parity/data/sp_dcm_f64_jaxmd_ase.npz', 'data/analysis/engine_parity/data/sp_dcm_f64_jaxmd_ase.npz', ['F_jaxmd']),
    ('$MR/analysis/esp_polarization/data/desp_aco_min.npz', 'data/analysis/esp_polarization/data/desp_aco_min.npz', ['R', 'Z', 'dESP_cgenff_plane', 'dESP_qm_plane', 'plane_ang', 'plane_axes', 'plane_mask', 'plane_origin', 'plane_shape']),
    ('$MR/analysis/esp_polarization/data/desp_summary.csv', 'data/analysis/esp_polarization/data/desp_summary.csv', None),
    ('$MR/analysis/figure_uq_audit/data/manybody_clusters.csv', 'data/analysis/figure_uq_audit/data/manybody_clusters.csv', None),
    ('$MR/analysis/figure_uq_audit/data/rdf_blocks_cg.npz', 'data/analysis/figure_uq_audit/data/rdf_blocks_cg.npz', ['*ALL*', 'cg_ACO_C(O)-C(O)_g', 'cg_ACO_C(O)-C(O)_se', 'cg_ACO_O-H(methyl)_g', 'cg_ACO_O-H(methyl)_se', 'cg_ACO_O-O_g', 'cg_ACO_O-O_se', 'cg_ACO_com_g', 'cg_ACO_com_se', 'cg_ACO_r', 'cg_DCM_C-C_g', 'cg_DCM_C-C_se', 'cg_DCM_Cl-Cl_g', 'cg_DCM_Cl-Cl_se', 'cg_DCM_H-Cl_g', 'cg_DCM_H-Cl_se', 'cg_DCM_com_g', 'cg_DCM_com_se', 'cg_DCM_r']),
    ('$MR/analysis/figure_uq_audit/data/rdf_blocks_ml.npz', 'data/analysis/figure_uq_audit/data/rdf_blocks_ml.npz', ['*ALL*', 'ml_ACO_C(O)-C(O)_g', 'ml_ACO_C(O)-C(O)_se', 'ml_ACO_O-H(methyl)_g', 'ml_ACO_O-H(methyl)_se', 'ml_ACO_O-O_g', 'ml_ACO_O-O_se', 'ml_ACO_com_g', 'ml_ACO_com_se', 'ml_ACO_r', 'ml_DCM_C-C_g', 'ml_DCM_C-C_se', 'ml_DCM_Cl-Cl_g', 'ml_DCM_Cl-Cl_se', 'ml_DCM_H-Cl_g', 'ml_DCM_H-Cl_se', 'ml_DCM_com_g', 'ml_DCM_com_se', 'ml_DCM_r']),
    ('$MR/analysis/parity_report/data/student_vs_teacher_aco.npz', 'data/analysis/parity_report/data/student_vs_teacher_aco.npz', ['E_pred', 'E_ref', 'F_pred', 'F_ref', 'N', 'kind']),
    ('$MR/analysis/parity_report/data/student_vs_teacher_dcm.npz', 'data/analysis/parity_report/data/student_vs_teacher_dcm.npz', ['E_pred', 'E_ref', 'F_pred', 'F_ref', 'N', 'kind']),
    ('$MR/analysis/si_figs/data_gen/renders/aco_box_md.png', 'data/analysis/si_figs/data_gen/renders/aco_box_md.png', None),
    ('$MR/analysis/si_figs/data_gen/renders/dcm_box_md.png', 'data/analysis/si_figs/data_gen/renders/dcm_box_md.png', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/figs/s2/fig_s2_window_data.npz', 'data/handoff/pbc_mlmm/figs/s2/fig_s2_window_data.npz', ['*ALL*', 'ACO|C=O stretch|ML/MM, E3x one-body (JAX gas, liquid T)', 'ACO|C=O stretch|ML/MM, fixed CGenFF charges (JAX gas, liquid T)', 'ACO|C=O stretch|full CGenFF, fixed CGenFF charges (CHARMM gas)', 'DCM|C-Cl asym. stretch|ML/MM, E3x one-body (JAX gas, liquid T)', 'DCM|C-Cl asym. stretch|ML/MM, fixed CGenFF charges (JAX gas, liquid T)', 'DCM|C-Cl asym. stretch|full CGenFF, fixed CGenFF charges (CHARMM gas)']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s11_hole_tl.json', 'data/handoff/pbc_mlmm/results/s11_hole_tl.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s1_raw/pbc_aco_aco36_pet_f32.json', 'data/handoff/pbc_mlmm/results/s1_raw/pbc_aco_aco36_pet_f32.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s1_raw/pbc_aco_aco36_pet_f64.json', 'data/handoff/pbc_mlmm/results/s1_raw/pbc_aco_aco36_pet_f64.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s1_raw/pbc_dcm_dcm36_pet_f32.json', 'data/handoff/pbc_mlmm/results/s1_raw/pbc_dcm_dcm36_pet_f32.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s1_raw/pbc_dcm_dcm36_pet_f64.json', 'data/handoff/pbc_mlmm/results/s1_raw/pbc_dcm_dcm36_pet_f64.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s1_raw/viri_forensics_runs.json', 'data/handoff/pbc_mlmm/results/s1_raw/viri_forensics_runs.json', None),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s2_ir_spectra.npz', 'data/handoff/pbc_mlmm/results/s2_ir_spectra.npz', ['aco_cgenff_liquid|fixed CGenFF charges|I', 'aco_cgenff_liquid|fixed CGenFF charges|wn', 'aco_mlmm_gas_jax_T300|fixed CGenFF charges|I', 'aco_mlmm_gas_jax_T300|fixed CGenFF charges|wn', 'aco_mlmm_liquid_T300|E3x one-body|I', 'aco_mlmm_liquid_T300|E3x one-body|wn', 'aco_mlmm_liquid_T300|fixed CGenFF charges|I', 'aco_mlmm_liquid_T300|fixed CGenFF charges|wn', 'dcm_cgenff_liquid|fixed CGenFF charges|I', 'dcm_cgenff_liquid|fixed CGenFF charges|wn', 'dcm_mlmm_gas_jax_T300|fixed CGenFF charges|I', 'dcm_mlmm_gas_jax_T300|fixed CGenFF charges|wn', 'dcm_mlmm_liquid|E3x one-body|I', 'dcm_mlmm_liquid|E3x one-body|wn', 'dcm_mlmm_liquid|fixed CGenFF charges|I', 'dcm_mlmm_liquid|fixed CGenFF charges|wn']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_aco_mp2_scratch_seed1.npz', 'data/handoff/pbc_mlmm/results/s7/curves_aco_mp2_scratch_seed1.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_aco_mp2_scratch_seed2.npz', 'data/handoff/pbc_mlmm/results/s7/curves_aco_mp2_scratch_seed2.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_aco_mp2_transfer_seed1.npz', 'data/handoff/pbc_mlmm/results/s7/curves_aco_mp2_transfer_seed1.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_aco_mp2_transfer_seed2.npz', 'data/handoff/pbc_mlmm/results/s7/curves_aco_mp2_transfer_seed2.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_dcm_mp2_scratch_seed1.npz', 'data/handoff/pbc_mlmm/results/s7/curves_dcm_mp2_scratch_seed1.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_dcm_mp2_scratch_seed2.npz', 'data/handoff/pbc_mlmm/results/s7/curves_dcm_mp2_scratch_seed2.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_dcm_mp2_transfer_seed1.npz', 'data/handoff/pbc_mlmm/results/s7/curves_dcm_mp2_transfer_seed1.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/handoff/pbc_mlmm_2026-09-26/results/s7/curves_dcm_mp2_transfer_seed2.npz', 'data/handoff/pbc_mlmm/results/s7/curves_dcm_mp2_transfer_seed2.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/training/acodcm/aco_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/train.npz', 'data/training/acodcm/aco_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/train.npz', ['kind', 'r_com']),
    ('$MR/training/acodcm/aco_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/valid.npz', 'data/training/acodcm/aco_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/valid.npz', ['kind', 'r_com']),
    ('$MR/training/acodcm/dcm_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/train.npz', 'data/training/acodcm/dcm_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/train.npz', ['kind', 'r_com']),
    ('$MR/training/acodcm/dcm_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/valid.npz', 'data/training/acodcm/dcm_clusters_multiseed_pet-omol-l_seedsplit_frags_v2/valid.npz', ['kind', 'r_com']),
    ('$MR/training/acodcm_mp2/results/curves_aco_mp2_scratch.npz', 'data/training/acodcm_mp2/results/curves_aco_mp2_scratch.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/training/acodcm_mp2/results/curves_aco_mp2_transfer.npz', 'data/training/acodcm_mp2/results/curves_aco_mp2_transfer.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/training/acodcm_mp2/results/curves_dcm_mp2_scratch.npz', 'data/training/acodcm_mp2/results/curves_dcm_mp2_scratch.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/training/acodcm_mp2/results/curves_dcm_mp2_transfer.npz', 'data/training/acodcm_mp2/results/curves_dcm_mp2_transfer.npz', ['epoch', 'valid_energy_mae']),
    ('$MR/training/acodcm_mp2/results/preds_aco_student_valid.npz', 'data/training/acodcm_mp2/results/preds_aco_student_valid.npz', ['E_pred', 'E_ref']),
    ('$MR/training/acodcm_mp2/results/preds_dcm_student_valid.npz', 'data/training/acodcm_mp2/results/preds_dcm_student_valid.npz', ['E_pred', 'E_ref']),
    ('$MR/training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json', 'data/training/octanol/freeenergy/mlmm_chain/ft3sol_100/kow_results_multiframe.json', None),
    ('$MS/figdata/dcm_aco/MANIFEST.csv', 'data/figdata/dcm_aco/MANIFEST.csv', None),
    ('$MS/figdata/mwo_kow_lj/MANIFEST.csv', 'data/figdata/mwo_kow_lj/MANIFEST.csv', None),
    ('$MS/figdata/pbc_charges_ir/MANIFEST.csv', 'data/figdata/pbc_charges_ir/MANIFEST.csv', None),
]

def scrub(t):
    t = re.sub(r"/mmhome/boittier/home/(metatomic-runs/)?", "<home>/", t)
    t = re.sub(r"~/metatomic-runs/", "<home>/", t)
    t = re.sub(r"(?<![\w])metatomic-runs/", "<home>/", t)
    t = re.sub(r"/tmp/claude-[^\s\"',]*", "<tmp>", t)
    return t.replace("boittier", "user")

def scrub_arr(a):
    if a.dtype.kind in "OUS":
        f = np.vectorize(lambda x: scrub(x) if isinstance(x, str) else x, otypes=[a.dtype])
        return f(a) if a.size else a
    return a

MR = os.environ["MR"].rstrip("/"); MS = os.environ["MS"].rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for src, dst, keys in FILEMAP:
    s = src.replace("$MR", MR).replace("$MS", MS); d = os.path.join(ROOT, dst)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if keys is None or not s.endswith(".npz"):
        if s.endswith((".csv", ".json", ".txt")):
            t = open(s).read()           # scrub machine-specific absolute paths from text data
            open(d, "w").write(scrub(t))
        else:
            shutil.copyfile(s, d)
    else:
        z = np.load(s, allow_pickle=True)
        ks = z.files if "*ALL*" in keys else keys
        np.savez_compressed(d, **{k: scrub_arr(z[k]) for k in ks})
    print(dst, os.path.getsize(d))

# Fig. 3c: JAX-MD float64 NVE series, stored as .h5 in the original run directory; only two datasets are plotted.
import h5py
h = h5py.File(os.path.join(MR, "analysis/engine_parity/runs/restart/J_from_S0/md/pbc_nve_jaxmd_nve.h5"))
d = os.path.join(ROOT, "data/analysis/engine_parity/runs/restart/J_from_S0/md/pbc_nve_jaxmd_nve.npz")
os.makedirs(os.path.dirname(d), exist_ok=True)
np.savez_compressed(d, time_ps=h["time_ps"][:], total_energy=h["total_energy"][:])
print(d, os.path.getsize(d))
