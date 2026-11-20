# Traces that stop short of the x-axis: proposed caption edits for v0.tex (20 Nov)

The figures were regenerated and copied to figures/main/. v0.tex was not edited. Each edit replaces the exact OLD string (it occurs once in v0.tex) with NEW.
No reported number changed: the logged means (DCM 1.2594 ± 0.0064 / CGenFF 1.2151 ± 0.0024; acetone 0.8195 ± 0.0006 / 0.7577 ± 0.0013; t_{A=0.5} 32/9/14 ps) are identical to the previous build.

Longer data checked first, and none is usable:
- DCM: mp2_val/dcm_npt_T300_300ps_pet_cont300_s3 ran 300 ps but has a bad virial (S1 forensics, trace -1062 vs -1392), which is why it was excluded. s4 stopped at 47 ps, and s6–s8 (19 Nov) were killed at step 0 (bad call-1 / molecule extent). The acodcm_store holds only dcm_npt_36A (chunked, biased) and dcm_npt_cont150 (= r150).
- Acetone: aco_npt_live/data.json has s3 = 300 ps (t_end 300), and no continuation exists.
- Mixing: results_mlmm.json and runs/mlmm/md_slabm_L32_* end where the CSV ends, and nothing newer than 12 Oct exists.

## 1. Fig. 3 (fig:dcm), panel (a): axis 0–150 ps (was 0–500)

OLD:
```
(a) NpT density at 300 K and 1 atm: ML/MM (orange; thin lines, three replicas; bold line, mean over the replicas still running; light band, $\pm$1 SD between replicas; dark band, $\pm$SE of the mean) and CGenFF (blue-green, one replica; band, whole-run mean $\pm$ 5-block SE) against experiment (black); hatched, discarded equilibration (50~ps).
```
NEW:
```
(a) NpT density at 300 K and 1 atm, shown for the first 150~ps (the length of the shortest replica; the replicas ran 150, 183 and 300~ps, and the quoted means use each full run after the discarded 50~ps): ML/MM (orange; thin lines, three replicas; bold line, mean over the replicas; light band, $\pm$1 SD between replicas; dark band, $\pm$SE of the mean) and CGenFF (blue-green, one 2200~ps replica drawn over the same 150~ps; band, whole-run mean $\pm$ 5-block SE) against experiment (black); hatched, discarded equilibration (50~ps).
```

Same caption, panel (b). The H–Cl and Cl–Cl RMC reference curves end at 7.9 Å on the 2–12 Å axis because the source panels (Pothoczki 2010 Fig. 4d,f) end at 8 Å (data/expt_rdf/README.md). The figure is unchanged; this edit only explains it.

OLD:
```
Pothoczki et al.\cite{pusztai:2010} (uncertainty 0.05--0.09~\AA\ in $r$, 0.015--0.035 in $g$);
```
NEW:
```
Pothoczki et al.\cite{pusztai:2010} (uncertainty 0.05--0.09~\AA\ in $r$, 0.015--0.035 in $g$; the H--Cl and Cl--Cl source panels end at 8~\AA, and so do these two curves);
```

## 2. Acetone figure (fig:aco), panel (a): axis 0–300 ps (was 0–500; replica s3 ended at 300)

OLD:
```
(a) NpT density at 300 K: ML/MM (orange; thin lines, three replicas; bold line, mean over replicas;
```
NEW:
```
(a) NpT density at 300 K, shown for the first 300~ps (the length of the shortest replica; the replicas ran 300, 500 and 500~ps, and the quoted means use each full run after the discarded 20~ps): ML/MM (orange; thin lines, three replicas; bold line, mean over replicas;
```
The CGenFF clause of this caption ("CGenFF (blue-green, one replica; band, whole-run mean ...") stays as it is. It may optionally read "one 2200~ps replica drawn over the same 300~ps".

## 3. Fig. 7 (fig:mwo), panel (c): axis 0–237 ps (was 0–1500)

Rule implemented: the axis ends at the longest time at which every model still has at least three runs, which the ±SD/SE bands need. This is the third-longest guard run, 237 ps. Only runs that reach 237 ps are drawn, so every thin line, mean and band spans the whole axis, and n is constant (3/5/3).

What was dropped from the drawing:
- Original-student runs r1 (crashed at 106 ps) and cb0 (crashed at 141 ps).
- All data after 237 ps: classical to 1500 ps; the original student's late plateau (two runs survive to 1500 ps at A = 0.11 and 0.16, the others crash at 291, 610 and 974 ps); guard runs at 564 and 663 ps.
- The crash crosses and their legend entry.
- Selection effect: the two undrawn original runs mix fastest (tau 318 and 331 ps in results_mlmm.json, against 421–1638 ps for the others). Before about 141 ps the drawn 5-run original mean therefore lies above the old 7-run mean; after that the two agree.
- Please check: the mixing CSV labels the classical model "TIP4P/2005+OPLS", while panel (b) uses TIP3P/CGenFF. The NEW caption says only "classical"; name the model if wanted.
- Please check: the legend half-times (median first crossing of A = 0.5 over all runs) give the original student 9 ps, ahead of the guard's 14 ps, yet the guard mean visibly decays faster. The numbers are unchanged; the first-crossing metric is noisy.

The legend half-times and run counts still use all runs, as before. The legend reads e.g. "ML/MM orig.: t_{A=0.5} = 9 ps (7/7), 5 shown".

Alternative, not implemented: axis to 564 ps (where the guard mean, n ≥ 2, ends). This keeps more of the original-student decay, but crashed runs would stop mid-panel (crosses at 106, 141, 291 and 237 ps), the guard band would end at 237 ps, and n would change along the axis.

OLD:
```
(c) Slab mixing order parameter $A(t)$: thin lines, runs; thick lines, model means over runs still running; light bands, $\pm$1 SD between runs, and dark bands, $\pm$SE of the mean, where at least three runs are running; crosses, runs ended before 1500\,ps.
```
NEW:
```
(c) Slab mixing order parameter $A(t)$ of the classical model (blue-green), the original ML/MM student (orange, solid) and the guard fine-tuned ML/MM model (orange, dashed), shown for the first 237~ps, the longest time reached by all three guard runs: thin lines, runs that reach 237~ps (classical 3 of 3, original 5 of 7, guard 3 of 3); thick lines, model means; light bands, $\pm$1 SD between runs; dark bands, $\pm$SE of the mean. Half-mixing times $t_{A=0.5}$ in the legend are from all runs. The runs were set up for 1500~ps; 5 of the 7 original runs (at 106, 141, 291, 610 and 974~ps) and all three guard runs (at 237, 564 and 663~ps) crashed before then. The two complete original runs end at $A=0.11$ and 0.16, and the classical runs at 0.02--0.04.
```

## 4. Other main figures checked

A scripted check of every Line2D x-extent against xlim (1 % tolerance) was run on fig03_dmc, fig05_dcm, fig06_acetone, fig06_water_methanol_octanol and fig07_kow_lj, and all of them were inspected by eye.
- Only the RMC reference curves in item 1 still end early. The other hits are axis padding on discrete or scan axes: the fig06 (a) state index and the fig03 (b) H–H path.
- fig01_pbc_validation, fig09_dcmnet and fig07_ir are written by make_figs_pbc_charges_ir.py (fig07_ir also by make_fig07_ir.py), and fig02_data by make_figs_si.py. These were checked by eye only and not rebuilt. By eye they show no time trace that stops short: fig01 (b) NVE runs span 0–1 ns and 0–40/50 ps. The fig09 (f) grey asymptote guides are deliberately short.

Side effect: the span check re-ran make_fig03_dmc.py and make_fig07_simple.py, which rebuilt out/fig03_dmc.pdf, out/fig07_kow_lj.pdf and out/figS13_lj_tuning.pdf. Their scripts are unchanged, and these PDFs were NOT copied to the manuscript.
Overlap checker: fig05_dcm reported ('(a)', '1.350') and fig06_acetone ('200', '−5000') with the unmodified HEAD script as well. Both pairs are labels of ticks outside the view that are never drawn. make_figs_dcm_aco.py now hides labels of off-view ticks before the check (hide_offview_ticklabels), and all three rebuilt figures report no overlaps.
