# Figs 3 and 4 (DCM, acetone liquids): style review against the main-figure set (22 Nov 2026)

Rendered at 110 dpi (gs; pdftoppm not installed) and compared with all main figures in
`figures/main/` (fig01_pbc_validation, fig03_dmc, fig09_dcmnet, fig07_ir, fig06_water_methanol_octanol,
fig07_kow_lj). State reviewed: `make_figs_dcm_aco.py` with the full-length JAX-MD NpT replicas
(uncommitted), CGenFF CSVs from e4edcd2.

## What already matches the set
- Font sizes (6.6-7.5 pt ticks/labels, 6.8 pt text blocks), 0.6 pt spines, light grid: same as Figs 1, 6 (DCMnet), IR.
- Bold "(a)" panel tags in parentheses: same as Figs 1, 6 (DCMnet), IR. (fig03_dmc, fig06_water_methanol_octanol and
  fig07_kow_lj use bare bold "a"; that inconsistency is outside this figure pair.)
- Palette: caramel orange (ML/MM), blue-green (CGenFF), green/moss (JAX-MD), yellow (lambda_eps), purple (RI-MP2), red
  (contact-repaired), black (experiment). No blue, no bright orange.
- Repeats convention (thin replicas, bold mean, +-1 SD / +-SE bands, hatched equilibration) as in Fig. 1(b) and the
  Kow mixing panel.
- Value text blocks coloured by series; legend labels coloured by series.

## Problems (journal figure-editor view)
1. **Panel (a), JAX-MD sub-axis is too narrow for what it carries.** The JAX-MD replicas are now the headline ML/MM
   density (1 ns, n = 3), yet they get ~40% of the panel width while 1000 ps is squeezed into ~1 inch. With a 10 ps
   running mean the three replicas, the bands and the bold mean merge into one green fuzz at print size; individual
   replicas cannot be told apart and the 100 ps hatched equilibration is a sliver.
2. **No engine labels on the sub-axes.** The two halves of (a) share a y axis but differ in x range and engine; the only
   cue is the colour and the text block at the bottom. The code comment promises "engine names as sub-axis titles" but
   none are drawn. Fig. 1(b) titles its sub-axes ("DCM, n = 4"); (a) should do the same.
3. **JAX-MD x ticks** (DCM: 400, 800 only; acetone: 200, 400) are sparse and the first labelled tick is far from the
   origin; with a wider axis 250/500/750/1000 (DCM) and 100-500 (acetone) read better.
4. **Smoothing differs in apparent roughness between the sub-axes.** CHARMM: 3.75 ps window on a 150 ps axis (2.5% of
   width); JAX-MD: 10 ps on 1000 ps (1%), so the right sub-axis looks noisier at the same print size. Use the same
   fraction of the axis.
5. **Acetone (a) top margin**: CHARMM traces touch the 0.84 upper limit.
6. **Fig. 4(b) pictograms** sit on the plateaus and under the reference curves and text blocks (5 overlap-check errors:
   pictogram over EPSR line, over 'Ref. no max.' text, over ML/MM band). Fig. 3(b) places the peak blocks outside the
   axes on the right with the pictogram above each plateau; Fig. 4(b) uses a different in-axes layout. Make 4(b) follow
   3(b).
7. **Pictogram size** differs between the two figures (24 pt DCM vs 34 pt acetone) for no reason.
8. The experiment line in (a) runs across both sub-axes at full weight; in acetone it reads like a frame/axis-break line.
   Acceptable (black solid = experiment everywhere in the set), not changed.
9. Panel (c) B2 has 8-9 curves and a long value block; dense but legible and consistent with the set; not changed.
   Note: the lambda_eps-scaled curves (yellow, Fig. 3(c)) derive from the 1.290 g/cm3 fit and will change after the
   lambda_eps refit at 1.300.

## Changes made (make_figs_dcm_aco.py only; figstyle.py untouched)
- (a): sub-axis width ratio CHARMM : JAX-MD = 1 : 1.25 (was 1.35 : 1); engine titles above each sub-axis in the
  series colour ("CHARMM/MLpot", "JAX-MD"), so the value blocks now read "ML/MM (+-x%)" (shorter; the old
  "CHARMM/MLpot (+4.4%)" line ran into the y tick labels once (b) took more width); JAX-MD running-mean window =
  2.5% of the axis span (DCM 25 ps, acetone 13 ps), same fraction as CHARMM; JAX-MD ticks every 250 ps (DCM) /
  200 ps (acetone) with minor ticks; acetone y top 0.845.
- (b) acetone: peak blocks outside the axes to the right, pictograms above each plateau at r = 10.6 A, as in
  Fig. 3(b); pictogram width 26 pt in both figures.
- check_text_overlap: fig05 0 errors / 0 warnings; fig06 0 errors (was 5), 2 pre-existing warnings in (c) (white-boxed
  B2 block over a curve).
- PNGs: review_round1/fig34_png/ (before = manuscript version and the uncommitted JAX-MD version; after).
