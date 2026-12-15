"""Numerical reference for coupling and gradient method tests."""

import jax
import jax.numpy as jnp
import numpy as np


def _is_differentiable(path, leaf):
    """Floating-point leaves (arrays or Python floats) outside the prepared
    ``_internal`` bookkeeping."""
    if jax.tree_util.keystr(path).startswith("['_internal']"):
        return False
    dtype = getattr(leaf, "dtype", None)
    if dtype is None:
        return isinstance(leaf, float)
    return jnp.issubdtype(dtype, jnp.floating)


def trajectory_vjp(model, config):
    """Compare entire trajectories using one reproducible cotangent per output."""
    paths_leaves, treedef = jax.tree_util.tree_flatten_with_path(config)
    indices = [
        i for i, (path, x) in enumerate(paths_leaves) if _is_differentiable(path, x)
    ]
    leaves = [x for _, x in paths_leaves]

    def trajectory(values):
        args = leaves.copy()
        for i, x in zip(indices, values):
            args[i] = x
        return model(treedef.unflatten(args)).ys

    ys, pullback = jax.vjp(trajectory, [leaves[i] for i in indices])
    weights = jnp.asarray(
        np.random.default_rng(7).normal(size=ys.shape), dtype=ys.dtype
    )
    paths = [jax.tree_util.keystr(paths_leaves[i][0]) for i in indices]
    return ys, dict(zip(paths, pullback(weights)[0], strict=True))
