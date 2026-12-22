"""First variations at a flat fiducial cosmology."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cosmograd import LCDM, EisensteinHu
from jax import Array
from scipy.special import spherical_jn

from ellx import geometry, physics
from ellx.integrate import FFTLog, Limber
from ellx.transfers import compute_transfer_functions


def test_lensing_response() -> None:
    """Compare cumulative windows to direct source-plane integration."""
    chi = jnp.linspace(100, 4000, 100)
    sel = jnp.exp(-(((chi - 2500) / 500) ** 2)) / 500

    def window(omega: Array) -> Array:
        bg = LCDM(H0=67.4, omega_m=0.3, omega_k=omega)
        return physics.lensing_efficiency(chi, sel, geometry.spatial_curvature(bg))

    def direct(omega: float) -> np.ndarray:
        h0 = float(LCDM(H0=67.4, omega_m=0.3).hubble_constant)
        sine = np.sin if omega < 0 else np.sinh
        r = np.asarray(chi) * h0 * np.sqrt(abs(omega))
        ratio = sine(np.maximum(r[None, :] - r[:, None], 0)) / sine(r)
        return np.trapezoid(ratio * np.asarray(sel), chi, axis=1)

    step = 1e-4
    np.testing.assert_allclose(
        jax.jacfwd(window)(0.0), (direct(step) - direct(-step)) / (2 * step), atol=1e-9
    )


@pytest.mark.parametrize("term", ["density", "velocity", "rsd"])
def test_radial_response(term: str) -> None:
    """Compare FFTLog with direct quadrature of the shifted regular solution."""
    plan = FFTLog(zmax=4, n_chi=1024, pad=1)
    chi = plan.chi_grid((10.0, 10000.0))
    w = np.maximum(1 - ((chi - 2000) / 800) ** 2, 0) ** 8 / 800
    ell = 8

    def project(curvature: Array) -> tuple[Array, Array]:
        source = plan.sources(
            [term],
            jnp.asarray(w[None]),
            chi,
            ell,
            lambda k: {term: jnp.ones_like(k)},
            curvature,
        )
        return source(jnp.asarray(float(ell)))

    (_, grid), (response, _) = jax.jvp(project, (0.0,), (1.0,))
    idx = np.searchsorted(grid, [0.004, 0.005, 0.006])
    k = np.asarray(grid)[idx, None]
    r = chi[w > 0]

    def direct(curvature: float) -> np.ndarray:
        p = np.sqrt(k**2 + curvature * (1 - ell * (ell + 1) / 3))
        m = np.arange(1, ell + 1)
        norm = np.prod(np.sqrt(k**2 + (1 - m**2) * curvature) / p, axis=1)[:, None]
        root = np.sqrt(abs(curvature))
        sine = np.sin if curvature > 0 else np.sinh
        phi = norm * r * root / sine(root * r) * spherical_jn(ell, p * r)
        # Move radial derivatives onto the compact window by parts.
        from numpy.polynomial import Polynomial

        profile = Polynomial([1, 0, -1]) ** 8
        order = ("density", "velocity", "rsd").index(term)
        window = profile.deriv(order)((r - 2000) / 800) / 800
        return np.trapezoid(phi * window * (-1 / (800 * k)) ** order, r, axis=1)

    step = 1e-11
    np.testing.assert_allclose(
        response[0, idx], (direct(step) - direct(-step)) / (2 * step), rtol=1e-5
    )


def test_distance_lensing_response() -> None:
    """Differentiate the source displacement before integrating over sources."""
    chi = jnp.linspace(100, 4000, 100)
    sel = jnp.exp(-(((chi - 2500) / 500) ** 2)) / 500
    conformal = 0.00025

    def efficiency(curvature: Array) -> Array:
        gamma = physics.distance_gamma(chi, conformal, 0.0, curvature)
        _, c = geometry.transverse(chi, curvature)
        beta = physics.distance_lensing_beta(gamma, 0.0, 0.0, 0.0, c)
        return physics.distance_lensing_efficiency(chi, sel, gamma, beta, curvature)

    def direct(curvature: float) -> Array:
        root = np.sqrt(abs(curvature))
        sine = jnp.sin if curvature > 0 else jnp.sinh

        def displacement(r: Array) -> Array:
            s, c = jax.jvp(lambda x: sine(root * x) / root, (r,), (jnp.ones_like(r),))
            return s / (conformal * s + c)

        def kernel(r: Array) -> Array:
            return displacement(r) * sine(root * (r - chi[:, None])) / sine(root * r)

        amp, derivative = jax.jvp(kernel, (chi,), (jnp.ones_like(chi),))
        integrand = sel * (derivative - 2 * conformal * amp)
        return jnp.triu((integrand[:, 1:] + integrand[:, :-1]) * jnp.diff(chi) / 2).sum(
            axis=1
        )

    step = 1e-11
    np.testing.assert_allclose(
        jax.jacfwd(efficiency)(0.0),
        (direct(step) - direct(-step)) / (2 * step),
        rtol=1e-6,
        atol=1e-4,
    )


def test_limber_response() -> None:
    """Compare all radial orders to mode-space integration on a fixed k grid."""
    terms = ("density", "velocity", "rsd")
    limber = Limber(zmax=5, n_chi=16385)
    ell = 20
    nu = ell + 0.5
    bounds = (100.0, 10000.0)

    def window(r: Array) -> Array:
        return jnp.exp(-0.5 * (jnp.log(r / 3000) / 0.12) ** 2)

    def spectra(omega: Array) -> Array:
        cosmo = EisensteinHu(LCDM(H0=70, omega_m=0.3, omega_k=omega, n_s=1.0))
        return limber.spectra(
            [(name,) for name in terms],
            lambda chi: [window(chi)[None, :] for _ in terms],
            lambda k: {name: k for name in terms},
            np.ones((1, 3)),
            np.array([ell]),
            bounds,
            cosmo,
        )[0] / (4 * jnp.pi * cosmo.primordial_power_spectrum(1.0))

    def modes(omega: float) -> np.ndarray:
        curvature = -omega * (70 / 299792.458) ** 2
        k = np.geomspace(nu / bounds[1], nu / bounds[0], 8193)
        q = np.sqrt(k**2 + curvature)
        root = np.sqrt(abs(curvature))
        inverse = np.arcsin if curvature > 0 else np.arcsinh

        def source(degree: int, order: int) -> np.ndarray:
            if order == 0:
                s = (degree + 0.5) / q
                r = inverse(root * s) / root
                return (
                    np.sqrt(np.pi / (2 * degree + 1))
                    * np.asarray(window(r))
                    * k
                    / q
                    / (1 - curvature * s**2) ** 0.25
                )
            down = degree * np.sqrt(q**2 - degree**2 * curvature)
            up = (degree + 1) * np.sqrt(q**2 - (degree + 1) ** 2 * curvature)
            return (
                down * source(degree - 1, order - 1)
                - up * source(degree + 1, order - 1)
            ) / ((2 * degree + 1) * k)

        v = np.stack([source(ell, n) for n in range(3)])
        return np.trapezoid(v[:, None] * v[None, :], np.log(k))

    step = 1e-4
    expected = (modes(step) - modes(-step)) / (2 * step)
    np.testing.assert_allclose(
        jax.jacfwd(spectra)(0.0), expected, rtol=1e-4, atol=1e-10
    )


def test_weyl_response() -> None:
    """At fixed early shape the curved Poisson factors cancel in Weyl ratios."""

    def ratio(omega: Array) -> Array:
        cosmo = EisensteinHu(LCDM(H0=70, omega_m=0.3, omega_k=omega))
        weyl = compute_transfer_functions(cosmo, jnp.array([0.00035, 0.01]))["lensing"]
        return weyl[0] / weyl[1]

    np.testing.assert_allclose(jax.grad(ratio)(0.0), 0.0, atol=1e-8)
