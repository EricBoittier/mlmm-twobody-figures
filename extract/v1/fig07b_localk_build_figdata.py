"""Provenance only: copy the Fig. 7(b) inputs (final-model local C=O force constants, 30 frames, 16 molecules/frame, plus recomputed CGenFF-form E_i) into
data/figdata/v1_fig07_ir/.  Source: ~/metatomic-runs/analysis/analysis_small_results_2026-12-06/ (scripts/fig7b_localk.py; README.md 'Fig 7(b) local k').
  fig7b_localk_energy_table.csv  frame, mol, E_i_kcal, k_i_eV_A2, r_CO_A, nu_local_cm1   (480 molecules)
  fig7b_summary.json             nu_gas_local, slope (+2.5 cm-1/(kcal/mol), 95% frame-bootstrap CI [-5.2, 11.8]), correlations
"""
import os, shutil
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("MLMM_ROOT", os.path.expanduser("~/metatomic-runs"))) / "analysis/analysis_small_results_2026-12-06"
OUT = REPO / "data/figdata/v1_fig07_ir"; OUT.mkdir(parents=True, exist_ok=True)
for f in ("fig7b_localk_energy_table.csv", "fig7b_summary.json"): shutil.copy(SRC / f, OUT / f)
