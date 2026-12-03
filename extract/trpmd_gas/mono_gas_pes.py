"""i-PI custom PES: ONE DCM monomer, ML monomer energy only (gas phase), float64 evaluation, EMA weights (self-contained copy of
ipi/mono_gas_pes.py + dmc/common.load/energy_fn). Gas leg of the quantum dH_vap: E_gas = <V> + <K_cv>.   -o ckpt=PATH"""
__DRIVER_NAME__ = "mono_gas"
__DRIVER_CLASS__ = "MonoGasDriver"
import contextlib, io
from pathlib import Path
import numpy as np
from ipi.pes.dummy import Dummy_driver
from ipi.utils.units import unit_to_user, unit_to_internal


class MonoGasDriver(Dummy_driver):
    def __init__(self, ckpt, *args, **kwargs):
        self.ckpt = ckpt; super().__init__(*args, **kwargs)

    def check_parameters(self):
        import jax, jax.numpy as jnp
        from e3x import ops
        from mmml.cli.misc.physnet_evaluate import _load_physnet_checkpoint
        jax.config.update("jax_enable_x64", True)
        Z = np.array([6, 1, 1, 17, 17])
        with contextlib.redirect_stdout(io.StringIO()):
            _, params, model = _load_physnet_checkpoint(Path(self.ckpt), 5, use_ema=True)
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, params)
        dst, src = ops.sparse_pairwise_indices(5)
        Zj, dj, sj = jnp.asarray(Z), jnp.asarray(dst, jnp.int32), jnp.asarray(src, jnp.int32)
        f = lambda pos: model.apply(params, atomic_numbers=Zj, positions=pos, dst_idx=dj, src_idx=sj)["energy"].reshape(())
        self.g = jax.jit(jax.value_and_grad(f)); self.jnp = jnp

    def compute_structure(self, cell, pos):
        R = unit_to_user("length", "angstrom", np.asarray(pos)).reshape(5, 3)
        e, g = self.g(self.jnp.asarray(R))
        if np.max(np.linalg.norm(R[1:3] - R[0], axis=1)) > 2.0:
            raise ValueError("broken C-H bond in gas monomer")
        return (np.asarray(unit_to_internal("energy", "electronvolt", float(e)), np.float64),
                np.asarray(unit_to_internal("force", "ev/ang", -np.asarray(g)), np.float64), np.zeros((3, 3)), "")
