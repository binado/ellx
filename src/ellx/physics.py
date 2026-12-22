r"""Radial windows of the individual physical contributions, as pure functions.

Every function returns the full radial amplitude :math:`W(\chi)` of one term on a
:math:`\chi` grid, with the redshift part of the linear transfer (growth) already
included, so that the angular spectrum of a term is

.. math::

    \Delta_\ell(k) = L(\ell)\, T(k) \int d\chi\, W(\chi)\, j_\ell^{(n)}(k\chi),

with :math:`T(k)` from :mod:`ellx.transfers`. Nothing here knows about
tracers. Number counts binned in redshift and in luminosity distance share
:func:`density`, :func:`png` and :func:`convergence`; distortions and lensing
efficiency have distance-space variants (:func:`lsd`,
:func:`distance_lensing_beta`, :func:`distance_lensing_efficiency`). Distances are in Mpc and :math:`H` in 1/Mpc (:math:`c = 1`).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ellx.geometry import transverse


def density(sel: ArrayLike, bias: ArrayLike, growth: ArrayLike) -> Array:
    r"""Intrinsic clustering :math:`b(z)\, D(z)\, dN/d\chi`."""
    return jnp.asarray(bias) * jnp.asarray(growth) * jnp.asarray(sel)


def rsd(sel: ArrayLike, growth_rate: ArrayLike, growth: ArrayLike) -> Array:
    r"""Kaiser redshift-space distortions :math:`-f(z)\, D(z)\, dN/d\chi`.

    Pair with ``bessel_derivative = 2`` and the matter transfer: the term is
    :math:`-f D\, T_\delta(k)\, j''_\ell(k\chi)`.
    """
    return -jnp.asarray(growth_rate) * jnp.asarray(growth) * jnp.asarray(sel)


def png(sel: ArrayLike, fnl: ArrayLike, bphi: ArrayLike) -> Array:
    r"""Local primordial non-Gaussianity :math:`(3/5)\, f_{\mathrm{NL}}\, b_\phi\, dN/d\chi`.

    Pair with the unit (primordial curvature) transfer.
    """
    return (3.0 / 5.0) * jnp.asarray(fnl) * jnp.asarray(bphi) * jnp.asarray(sel)


def velocity(
    sel: ArrayLike,
    hubble: ArrayLike,
    growth_rate: ArrayLike,
    growth: ArrayLike,
    z: ArrayLike,
) -> Array:
    r"""Radial peculiar velocity :math:`[a H f D]\, dN/d\chi`.

    Pair with ``bessel_derivative = 1`` and the velocity transfer
    :math:`T_\delta / k`.
    """
    z = jnp.asarray(z)
    return (
        jnp.asarray(hubble)
        * jnp.asarray(growth_rate)
        * jnp.asarray(growth)
        / (1.0 + z)
        * jnp.asarray(sel)
    )


def _reverse_cumulative(chi: Array, f: Array) -> Array:
    r"""Reverse cumulative trapezoid integral :math:`\int_\chi^{\chi_{\max}} f(\chi')\, d\chi'`."""
    dchi = jnp.diff(chi)
    area = 0.5 * (f[1:] + f[:-1]) * dchi
    tail = jnp.cumsum(area[::-1])[::-1]
    return jnp.concatenate([tail, jnp.zeros(1)])


def lensing_efficiency(
    chi: ArrayLike, sel: ArrayLike, curvature: ArrayLike | None = None
) -> Array:
    r"""Integrate :math:`S_K(\chi_s-\chi)/S_K(\chi_s)` over the source population.

    The addition identity reduces this to two reverse cumulative sums on
    the radial grid. Curvature terms are accurate through first order.
    """
    chi = jnp.asarray(chi)
    sel = jnp.asarray(sel)
    s, c = transverse(chi, curvature)
    return c * _reverse_cumulative(chi, sel) - s * _reverse_cumulative(chi, sel * c / s)


def distance_gamma(
    chi: ArrayLike, hubble: ArrayLike, z: ArrayLike, curvature: ArrayLike | None = None
) -> Array:
    r"""Luminosity-distance-space factor :math:`\gamma(\chi) = S_K\mathcal{H}/(C_K + S_K\mathcal{H})` with :math:`\mathcal{H} = H / (1 + z)`."""
    s, c = transverse(chi, curvature)
    chi_ch = s * jnp.asarray(hubble) / (1.0 + jnp.asarray(z))
    return chi_ch / (c + chi_ch)


def lsd(
    sel: ArrayLike, growth_rate: ArrayLike, growth: ArrayLike, gamma: ArrayLike
) -> Array:
    r"""Luminosity-distance-space distortions :math:`-2\gamma(z)\, f(z)\, D(z)\, dN/d\chi`.

    Pair with ``bessel_derivative = 2`` and the matter transfer: the term is
    :math:`-2\gamma f D\, T_\delta(k)\, j''_\ell(k\chi)` (Pedrotti et al. 2025,
    arXiv:2504.10482, Eq. A.8; Fonseca et al. 2023, arXiv:2304.14253, Eq. 2.64b).
    """
    return (
        -2.0
        * jnp.asarray(gamma)
        * jnp.asarray(growth_rate)
        * jnp.asarray(growth)
        * jnp.asarray(sel)
    )


def distance_lensing_beta(
    gamma: ArrayLike,
    hubble_prime_ratio: ArrayLike,
    s: ArrayLike,
    be: ArrayLike,
    radial_prime: ArrayLike = 1.0,
) -> Array:
    r"""Luminosity-distance-space lensing coefficient :math:`\beta(\chi)`.

    With :math:`C_K=S_K'` passed as ``radial_prime``, the radial displacement
    :math:`A=\gamma/\mathcal H` contributes its derivative via

    .. math::

        \beta = 2 - 5s - (2 + b_e)\gamma + dA/d\chi,\qquad
        dA/d\chi = \gamma^2\mathcal H'/\mathcal H^2 + (1-\gamma)^2/C_K^2,

    where ``hubble_prime_ratio`` is :math:`\mathcal{H}'/\mathcal{H}^2 = 1 + \dot{H}/H^2`
    and :math:`b_e` is the evolution bias, following Fonseca et al. (2023,
    arXiv:2304.14253; Erratum JCAP 06 (2024) E02).
    """
    gamma = jnp.asarray(gamma)
    return (
        3.0
        - 5.0 * jnp.asarray(s)
        - 4.0 * gamma
        + gamma**2 * (1.0 + jnp.asarray(hubble_prime_ratio))
        - gamma * jnp.asarray(be)
        + (1 - gamma) ** 2 * (1 / jnp.asarray(radial_prime) ** 2 - 1)
    )


def distance_lensing_efficiency(
    chi: ArrayLike,
    sel: ArrayLike,
    gamma: ArrayLike,
    beta: ArrayLike,
    curvature: ArrayLike | None = None,
) -> Array:
    r"""Luminosity-distance-space lensing efficiency :math:`g_{\mathrm{LDS}}(\chi)`.

    Computes

    .. math::

        g_{\mathrm{LDS}}(\chi) = \int_\chi n(\chi')\left[
            \frac{S_K(\chi'-\chi)}{S_K(\chi')}(\beta(\chi') - 2)
            + \frac{S_K(\chi)}{S_K(\chi') C_K(\chi')}(1 - \gamma(\chi'))
        \right] d\chi'

    in :math:`O(n_\chi)` via reverse cumulative trapezoid sums. Pair with
    :func:`convergence` and :math:`L(\ell) = -\ell(\ell + 1)` (Pedrotti et al.
    2025, arXiv:2504.10482, Eq. A.6).
    """
    chi = jnp.asarray(chi)
    sel = jnp.asarray(sel)
    gamma = jnp.asarray(gamma)
    beta = jnp.asarray(beta)
    s, c = transverse(chi, curvature)
    return c * _reverse_cumulative(chi, sel * (beta - 2.0)) - s * _reverse_cumulative(
        chi, sel * ((beta - 2.0) * c - (1 - gamma) / c) / s
    )


def cmb_efficiency(
    chi: ArrayLike, chi_star: ArrayLike, curvature: ArrayLike | None = None
) -> Array:
    r"""Single-source-plane efficiency :math:`S_K(\chi_* - \chi)/S_K(\chi_*)\, \Theta(\chi_* - \chi)`.

    The step is continuous (the efficiency vanishes linearly at :math:`\chi_*`);
    the double ``where`` keeps gradients away from a NaN branch.
    """
    chi = jnp.asarray(chi)
    chi_star = jnp.asarray(chi_star)
    inside = chi < chi_star
    efficiency = jnp.where(inside, chi_star - jnp.where(inside, chi, 0.0), 0.0)
    return transverse(efficiency, curvature)[0] / transverse(chi_star, curvature)[0]


def convergence(
    chi: ArrayLike, efficiency: ArrayLike, z: ArrayLike, growth: ArrayLike
) -> Array:
    r"""Weyl-potential projection :math:`(1 + z)\, D(z)\, g(\chi) / \chi`.

    Pass transverse distance as ``chi``.
    The physical window of every lensing-like term (CMB convergence, galaxy
    shear, magnification). Pair with ``chi_power = -1`` and the Weyl transfer.
    """
    z = jnp.asarray(z)
    return (1.0 + z) * jnp.asarray(growth) * jnp.asarray(efficiency) / jnp.asarray(chi)
