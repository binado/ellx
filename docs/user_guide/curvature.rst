Spatial curvature in Fisher forecasts
=====================================

Use the locked uv environment for the matching Eisenstein–Hu density
normalization. Build the fiducial model with a free curvature parameter,
even when its value is zero. For example, given tracers and multipoles,

.. code-block:: python

   import jax
   import ellx
   from cosmograd import LCDM, EisensteinHu

   def cosmology(p):
       return EisensteinHu(LCDM(H0=70.0, omega_m=0.3, omega_k=p["omega_k"]))

   model = ellx.Model(tracers, ells, cosmology, ellx.FFTLog(zmax=3.0),
                      fiducial={"omega_k": 0.0})
   params = model.default_params()

   def signal(omega_k):
       return model.cl({**params, "cosmo": {"omega_k": omega_k}}).signal

   derivative = jax.jacfwd(signal)(0.0)

Choose the grid to cover the tracer support. Keep grid nodes away from
discontinuous selection cutoffs when checking finite differences. The
Eisenstein–Hu backend starts at a fixed scale factor of 1e-5 using the
Mészáros mode. Its normalization changes flat spectra as well as their
curvature derivatives. Recompute the fiducial spectra before forecasting.

Scope
-----

Only values and first derivatives at flatness are supported. Use a
scale-independent growth model. The calculation keeps the primordial
spectrum and early transfer shape fixed as curvature varies at fixed
positive Laplacian wavenumber. It uses a continuous mode integral and
does not describe the discrete spectrum of a closed universe. Check
convergence with radial limits, sampling and FFTLog padding, especially
at low multipoles. The expansion is not uniform as :math:`k` approaches zero.

Conventions
-----------

Distances are in Mpc and :math:`K=-\Omega_k H_0^2` with :math:`c=1`.
The grid retains radial distance :math:`\chi`. Transverse distances
:math:`S_K=\chi-K\chi^3/6` and their derivatives :math:`C_K=S_K'`
enter the lensing ratios and luminosity-distance Jacobian.
The comoving density transfer contains :math:`k^2-3K`, which cancels the
corresponding denominator in the Weyl transfer for Eisenstein–Hu.

For FFTLog, let :math:`L=\ell(\ell+1)` and :math:`x=k\chi`. Expanding the
regular hyperspherical solution at fixed :math:`k` gives

.. math::

   \left.\partial_K\Phi_\ell\right|_0 =
   \frac{(x^2/6-L/12)j_\ell(x)+(1/2-L/6)xj'_\ell(x)}{k^2}.

Each power of radius multiplies the input window. Velocity and distortion
terms differentiate this expression once and twice in :math:`x`.

Limber uses :math:`q^2=k^2+K` and :math:`q S_K=\ell+1/2`.
For offset :math:`m`, write :math:`r=1+m/(\ell+1/2)` and
:math:`d=K\chi^2(r^2-1)`. The logarithmic window shift is
:math:`\ln r+d/6` and its amplitude factor is :math:`1+d/4`.
The derivative recurrence acquires a factor
:math:`1+(1-p^2)K/(2k^2)` at each step between degrees
:math:`p-1` and :math:`p`. The radial quadrature carries the remaining
:math:`\chi/S_K` factor. These corrections preserve the usual limitations
of the Limber approximation for narrow windows and low multipoles.
