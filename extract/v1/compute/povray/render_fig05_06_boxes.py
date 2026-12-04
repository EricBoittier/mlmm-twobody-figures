"""POV-Ray renders of one periodic box per liquid from the FINAL-model NpT runs (Fig. 5d DCM 439 molecules, Fig. 6d acetone 379 molecules).
Frame = last stored frame of dcm_final_s2/F01_dcm/npt013 and aco_final_s0/F04_aco/npt004; the h5 files hold no cell, so the cubic box length is
L = (sum of atomic masses / (density of that frame * N_A))^(1/3).  PSF (boxes_scaling) gives bonds and has the same atom order as the h5
(checked: atomic_numbers identical).  Uses the manuscript renderer make_renders.py (ASE -> POV-Ray, micromamba env 'povray').
Writes data/figdata/v1_fig05/dcm439_box.{png,json} and v1_fig06/aco379_box.{png,json}."""
import json, os, sys
from pathlib import Path
import numpy as np, h5py
from ase import Atoms
from ase.data import atomic_masses
HOME = Path.home(); REPO = Path(__file__).resolve().parents[4]
os.environ['RENDER_WORK'] = os.environ.get('RENDER_WORK', str(HOME / '6af46c5b96bf2904683cc45b/renders/_pov'))
sys.path.insert(0, str(HOME / '6af46c5b96bf2904683cc45b/renders'))
import make_renders as R
PAL = {1: (0.95, 0.93, 0.90), 6: (0.33, 0.32, 0.31), 8: (0.75, 0.31, 0.18), 17: (0.47, 0.58, 0.22)}  # H warm white, C graphite, O rust, Cl olive
RUNS = R.MR / 'analysis/mp2_dataset_2026-12-02/recreate/runs'
for tag, psf, h5, out in (('dcm', 'boxes_scaling/dcm439_36A/model.psf', 'dcm_final_s2/F01_dcm/npt013', REPO / 'data/figdata/v1_fig05'),
                          ('aco', 'boxes_scaling/aco379_36A/model.psf', 'aco_final_s0/F04_aco/npt004', REPO / 'data/figdata/v1_fig06')):
    _, Z, bonds = R.read_psf(R.MR / psf)
    f = h5py.File(RUNS / h5 / 'pbc_npt_jaxmd_npt.h5', 'r'); assert (np.array(f.attrs['atomic_numbers']) == Z).all()
    k = len(f['time_ps']) - 1; rho = float(f['density_g_cm3'][k]); P = f['positions'][k].astype(float)
    L = (atomic_masses[Z].sum() / (rho * 0.602214076)) ** (1 / 3)
    mols = R.molecules(len(Z), bonds); pos, _ = R.bfs_wrap(P, mols, bonds, L)
    at = Atoms(numbers=Z, positions=pos, cell=[L] * 3, pbc=True)
    R.OUT = out; c, r, t = R.style(Z, 0.5)
    c = [PAL[int(z)] for z in Z]   # same muted CPK as the Fig. 3 insets (render_fig03_overlays.py)
    name = {'dcm': 'dcm439_box', 'aco': 'aco379_box'}[tag]
    R.render(name, at, bonds, c, r, t, 1400, cell=True, meta=dict(source_trajectory=str(RUNS / h5), frame_index=int(k), density_g_cm3=rho,
             box_length_A=L, n_molecules=len(mols), box_length_note='from frame density, cubic', psf=str(R.MR / psf)))
