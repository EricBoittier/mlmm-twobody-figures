# NVE energy-conservation series for Fig. S14 (si:fig:cons, si:fig:cons2)

Source: `<home>/analysis/tbd_numbers_2026-11-19/I02/data/{inventory.json,series/*.npz}` (the inputs of the manuscript's
`analysis/check_items_2026-11-19/s14_build/make_figS14_v2.py`). Copied 20 Nov 2026 with these changes only:
- inventory.json keeps the 24 runs the figure uses (the filter in `scripts/make_figS14_conservation.py`: all CHARMM/MLpot runs and the new
  64-bit JAX-MD replicas with the corrected time step; earlier JAX-MD runs with the dt unit error and the `*_slice*` test runs dropped), same order;
  machine-specific path prefixes in `src` replaced by `<home>/`.
- each series npz keeps only `t_ps` and `E_kcal` (float64, full sampling, no downsampling); the per-run metadata strings are in inventory.json.
Total size about 220 kB.
