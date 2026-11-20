# Completeness-campaign collectors
Rebuild panel data (density, NpT RDF, K_ow frames, +-1 molecule analysis) from cluster runs into the reproducer layout. Not run by reproduce_all.py (needs the cluster runs).
Configure with environment variables or an untracked `extract/completeness/.env` (`export MM_RUNS=...`):
- `MM_RUNS`: root of the run/analysis tree (expects analysis/main_figs_completeness/{data,results,scripts}, training/octanol/...).
- `SCI_HOST`, `SCI_USER`: ssh alias and user of the remote cluster holding the JAX-MD runs.
- `MM_MS`: directory containing figstyle.py (default: current dir).
Entry point: `bash collect_all.sh [--kow]`; outputs under `$MM_RUNS/analysis/main_figs_completeness/results/repro_data/` (mirrors data/).
Note: the run root must contain analysis/main_figs_completeness (a symlink to the dated directory is fine).
