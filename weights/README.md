# Trained model weights (manifest)

The checkpoints behind the manuscript's numbers live in the **private** Hugging Face model repo
[EricBoi/mlmm-twobody-weights](https://huggingface.co/EricBoi/mlmm-twobody-weights) (private until publication; then make it public
and point the Data Availability statement at it). This folder holds only `MANIFEST.json` (sha256, size, cluster source path,
training job, epoch, EMA/raw, manuscript labels per model), so the figure repo pins exactly which weights it was made with.

```bash
hf auth login                      # token with read access to EricBoi/mlmm-twobody-weights
python scripts/fetch_weights.py --list
python scripts/fetch_weights.py                    # all models -> weights/hf/, sha256-verified
python scripts/fetch_weights.py --only dcm_student acetone_student
```

Loading: Orbax epoch dirs need explicit CPU sharding with orbax >= 0.12 and `ema_params`; the model card (README.md in the HF repo) has the snippet.
Third-party weights (PET-OMol-L teacher, PET-MAD-xs sampler, released QM9 DCMnet) and CHARMM/CGenFF files are not included;
`MANIFEST.json` -> `third_party_not_included` gives file names, sha256 and references.

36 models, 524 files, 22.7 MB.

| model | epoch | params | MB | used in |
|---|---|---|---|---|
| dcm_student | 140 | EMA | 1.16 | tab:models; fig:pbc; fig:dcm; tab:dcm; tab:lj; si:fig:data; si:fig:force-parity; si:fig:rotation; si:fig:fq; si:fig:defects(b, before); si:tab:mp2 (PET-OMol-L-trained row); scope: all ML/MM DCM/acetone liquid MD and static evaluations with the production model (sec:validation, sec:dcm, sec:aco; SI si:sec:pbc, si:sec:virial, si:sec:engines, si:sec:cost, si:sec:liquid, si:sec:b2, si:sec:dielectric text on ML/MM trajectories, si:sec:manybody) |
| acetone_student | 144 | EMA | 1.14 | tab:models; fig:pbc; fig:aco; tab:aco; fig:ir; tab:ir; tab:lj; si:fig:data; si:fig:force-parity; si:fig:rotation; si:fig:irbudget; si:tab:mp2 (PET-OMol-L-trained row); scope: all ML/MM DCM/acetone liquid MD and static evaluations with the production model (sec:validation, sec:dcm, sec:aco; SI si:sec:pbc, si:sec:virial, si:sec:engines, si:sec:cost, si:sec:liquid, si:sec:b2, si:sec:dielectric text on ML/MM trajectories, si:sec:manybody) |
| acetone_student_v2_ep100 | 100 | EMA | 0.58 | sec:aco text: "student family spans at least 0.55 cm-1" (members v2 ep100, v2 ep130, v1 ep86 vs production); si:fig:irbudget(c) |
| acetone_student_v2_ep130 | 130 | EMA | 0.59 | sec:aco text: "student family spans at least 0.55 cm-1" (members v2 ep100, v2 ep130, v1 ep86 vs production); si:fig:irbudget(c) |
| acetone_student_v1_ep86 | 86 | EMA | 0.58 | sec:aco text: "student family spans at least 0.55 cm-1" (members v2 ep100, v2 ep130, v1 ep86 vs production); si:fig:irbudget(c) |
| acetone_mp2_transfer_s0 | 397 | EMA | 1.15 | si:tab:mp2; si:fig:mp2; si:tab:ljfit (MP2 rows); si:tab:virial (MP2 row); si:sec:mp2 text (dHvap, D); si:fig:defects (before); sec:aco text (MP2-transfer student C=O 1767.3 cm-1) |
| acetone_mp2_scratch_s0 | 400 | EMA | 0.57 | si:tab:mp2; si:fig:mp2 |
| dcm_mp2_transfer_s0 | 400 | EMA | 1.17 | si:tab:mp2; si:fig:mp2; si:tab:ljfit (MP2 rows); si:tab:virial (MP2 row); si:sec:mp2 text (dHvap, D); si:fig:defects (before) |
| dcm_mp2_scratch_s0 | 399 | EMA | 0.58 | si:tab:mp2; si:fig:mp2 |
| acetone_mp2_transfer_s1 | 395 | EMA | 0.59 | si:tab:mp2; si:fig:mp2 |
| acetone_mp2_transfer_s2 | 400 | EMA | 0.59 | si:tab:mp2; si:fig:mp2 |
| acetone_mp2_scratch_s1 | 400 | EMA | 0.58 | si:tab:mp2; si:fig:mp2 |
| acetone_mp2_scratch_s2 | 334 | EMA | 0.58 | si:tab:mp2; si:fig:mp2 |
| acetone_mp2_scratch_1200ep | 1200 | EMA | 0.58 | si:sec:mp2 text (1200-epoch random start: 0.258/0.255 acetone, 0.158/0.256 DCM) |
| dcm_mp2_transfer_s1 | 400 | EMA | 0.59 | si:tab:mp2; si:fig:mp2 |
| dcm_mp2_transfer_s2 | 399 | EMA | 0.59 | si:tab:mp2; si:fig:mp2 |
| dcm_mp2_scratch_s1 | 393 | EMA | 0.58 | si:tab:mp2; si:fig:mp2 |
| dcm_mp2_scratch_s2 | 400 | EMA | 0.58 | si:tab:mp2; si:fig:mp2 |
| dcm_mp2_scratch_1200ep | 1198 | EMA | 0.58 | si:sec:mp2 text (1200-epoch random start: 0.258/0.255 acetone, 0.158/0.256 DCM) |
| dcm_repair_h2elim | 400 | EMA | 0.59 | fig:dmc; tab:dmc-dcm; si:tab:dmc-dcm; si:fig:dmc-conv; si:fig:defects(a); si:sec:defects text (D0 3.04, De 3.56); si:tab:dmc-bench |
| acetone_repair_ch | 398 | EMA | 0.61 | tab:dmc-aco; si:tab:dmc-aco; si:fig:dmc-conv; si:fig:defects(c); sec:aco text (ZPE 18265, De 5.644); si:tab:dmc-bench2 |
| dcm_repair_contact | 149 | EMA | 1.17 | si:fig:defects(b, after); si:tab:virial (Contact-repaired DCM, -612); si:sec:defects text |
| dcm_repair_bondstretch | 146 | EMA | 1.16 | si:sec:defects text (held-out force MAE +29 %; no turnover below 81 kcal/mol) |
| acetone_repair_bondstretch | 149 | EMA | 1.16 | si:sec:defects text (held-out force MAE -4 %; no turnover below 81 kcal/mol) |
| e3x_dipole_deployed | 250 | raw | 0.17 | tab:ir (Peak, learned dipoles); si:sec:ir |
| e3x_dipole_mp2clean | 250 | raw | 0.17 | si:sec:ir Dipoles paragraph (component RMSE 0.0041 e A); si:sec:dielectric; si:tab:dielectric |
| watmeoh_cap1_ep53 | 53 | EMA | 1.11 | fig:mwo(c) (ML/MM original student, slab mixing) |
| watmeoh_guard3_ft_ep58 | 58 | EMA | 1.15 | fig:mwo(c) (ML/MM guard fine-tune, slab mixing) |
| watmeoh_mdaug_ft_ep59 | 59 | EMA | 1.16 | tab:solv (all ML/MM entries); fig:mwo(b); sec:watmeoh text (rho 1.159, dG -8.66 / -4.77) |
| wmo_ft3_al5g3 | 200 | EMA | 0.35 | tab:kow; fig:kowlj; fig:mwo(f) (overlap, water fwd frame 0); sec:octanol text |
| dcmnet_n3_cgenff | 191 | raw | 0.12 | tab:charges (mean rows); tab:charges (best rows); fig:dcmnet; si:fig:embedded; sec:discussion/si text: DCMnet tail rescoring (+0.51 kcal/mol per molecule) |
| dcmnet_n3_qm | 81 | raw | 0.08 | tab:charges (mean rows) |
| dcmnet_n4_cgenff | 75 | raw | 0.07 | tab:charges (mean rows) |
| dcmnet_n4_qm | 117 | raw | 0.09 | tab:charges (mean rows); tab:charges (best rows); fig:dcmnet; si:fig:embedded |
| dcmnet_n3_desp_dimer | 148 | raw | 0.11 | fig:dcmnet(c); SI text: dESP-fitted DCMnet (n=3) fine-tuned from the released weights on the QM dESP of liquid dimers (test dESP RMSE 0.42 vs zero model 0.705; CGenFF-minimum dimer 0.19; 19-dimer mean 0.39 +- 0.17) |
| acetone_lincd_charges | - | n/a | 0.01 | tab:charges (Nuclear charges, conformation-dependent; one refitted set) |
