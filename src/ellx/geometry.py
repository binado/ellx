"""Radial geometry through first order in spatial curvature at flatness."""

import jax.numpy as jnp
from cosmograd import Background, FlatLCDM, FlatW0WaCDM
from jax import Array
from jax.typing import ArrayLike


def spatial_curvature(bg: Background) -> Array | None:
    """Return K in inverse square Mpc, skipping transforms for fixed flat models."""
    if isinstance(bg, (FlatLCDM, FlatW0WaCDM)):
        return None
    return bg.spatial_curvature


def transverse(chi: ArrayLike, curvature: ArrayLike | None) -> tuple[Array, Array]:
    r"""Return S_K and its radial derivative for a Fisher expansion about K=0."""
    chi = jnp.asarray(chi)
    if curvature is None:
        return chi, jnp.ones_like(chi)
    x = jnp.asarray(curvature) * chi**2
    return chi * (1 - x / 6), 1 - x / 2
