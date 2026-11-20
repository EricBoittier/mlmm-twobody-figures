#!/bin/bash
# Example environment for re-running the compute step on a cluster (NOT needed for the figures). Fill in your own paths.
export MMML_PERF=/path/to/mmml-checkout           # branch perf/mlmm-jaxmd (provides mmml/ and the CGenFF parameter file)
export TRAJ_STORE=/path/to/store/traj             # contains aco_npt_36A.npz, dcm_npt_36A.npz
export THERMO_STORE=/path/to/store/thermo         # optional: DYNA-log cross-check in aggregate_v2.py
export MMML_BOXES=/path/to/boxes                  # aco379_36A/model.{psf,crd}, dcm439_36A/model.{psf,crd}
export MMML_CKPT_DIR=/path/to/checkpoints         # aco_omol_l_A_v2_best.json, dcm_omol_l_A_v2_best.json
export CHARMM_HOME=/path/to/charmm CHARMM_LIB_DIR=/path/to/charmm/lib   # pyCHARMM (only the PSF is read)
export VIRIAL_OUT=out VIRIAL_TMP=tmp OMP_NUM_THREADS=6
for m in aco dcm; do
  python virial_hybrid.py $m --layers 1     # re-run on a crash: finished frames are skipped
  python virial_hybrid.py $m --layers 2
done
python aggregate_v2.py --frames-dir out --pairs-dir out --out data
python plot_virial.py --to-package
