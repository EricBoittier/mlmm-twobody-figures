#!/usr/bin/env python3
"""Harmonic frequencies of the DCM monomer with the production PhysNet checkpoint (float64): relax from the MP2 minimum, Hessian, H and D.
usage: python model_harmonic.py BUNDLE OUT.json"""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np, jax, jax.numpy as jnp
from e3x import ops
from scipy.optimize import minimize
from mmml.cli.misc.physnet_evaluate import _load_physnet_checkpoint

jax.config.update("jax_enable_x64", True)
B = Path(sys.argv[1]); ck = B / "ckpt/dcm_prod_final_s2_best.json"
with contextlib.redirect_stdout(io.StringIO()):
    _, params, model = _load_physnet_checkpoint(ck, 5, use_ema=True)
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, params)
Z = jnp.array([6, 1, 1, 17, 17]); dst, src = ops.sparse_pairwise_indices(5)
E = lambda x: model.apply(params, atomic_numbers=Z, positions=x.reshape(5, 3), dst_idx=jnp.asarray(dst), src_idx=jnp.asarray(src))["energy"].reshape(())
Ej = jax.jit(E); g = jax.jit(jax.grad(E)); H = jax.jit(jax.hessian(E))
x0 = np.loadtxt(B / "inputs/starts/gas_H.xyz", skiprows=2, usecols=(1, 2, 3)).ravel()
r = minimize(lambda x: float(Ej(jnp.asarray(x))), x0, jac=lambda x: np.asarray(g(jnp.asarray(x))), method="BFGS", options={"gtol": 1e-7})
x = r.x; gmax = float(np.abs(g(jnp.asarray(x))).max()); rmsd = float(np.sqrt(((x - x0) ** 2).reshape(5, 3).sum(1).mean()))
print(f"relaxed: max|grad| {gmax:.1e} eV/A, RMSD from MP2 minimum {rmsd:.4f} A")
Hm = np.asarray(H(jnp.asarray(x))).reshape(15, 15)
conv = np.sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27) / (2 * np.pi * 2.99792458e10)  # sqrt(eV/A^2/amu) -> cm^-1
out = {}
for iso, mH in (("H", 1.00782503), ("D", 2.01410178)):
    m = np.repeat([12.0, mH, mH, 34.96885268, 34.96885268], 3)
    ev = np.linalg.eigvalsh(Hm / np.sqrt(np.outer(m, m)))
    f = np.sort(np.sign(ev) * np.sqrt(np.abs(ev)) * conv)
    out[iso] = [round(float(v), 1) for v in f[6:]]
    print(iso, "lowest 6 (trans/rot):", " ".join(f"{v:.0f}" for v in f[:6]), "| modes:", " ".join(f"{v:.0f}" for v in f[6:]))
json.dump({"model_harmonic_cm-1": out, "max_grad_eV_A": gmax, "rmsd_from_mp2_min_A": rmsd,
           "note": "PhysNet dcm_prod_final_s2_best (float64), BFGS from inputs/starts/gas_H.xyz, 12C/1H/2H/35Cl masses, 6 lowest dropped"},
          open(sys.argv[2], "w"), indent=1)
