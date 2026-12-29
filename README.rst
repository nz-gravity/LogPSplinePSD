LogPSplinePSD
=============

``LogPSplinePSD`` estimates power spectral densities (PSDs) with Bayesian
log-P-splines. It supports univariate and multivariate time series, fits smooth
spectral matrices with NumPyro/JAX, and returns ``PSDResult`` outputs with
ArviZ-compatible ``xarray.DataTree`` posteriors.

Highlights
----------

- Log-domain P-spline models for positive PSDs.
- Multivariate Wishart likelihoods for spectral matrices.
- VI warm starts and factorised multivariate NUTS.
- Optional frequency-domain coarse graining.
- Scalar time-varying fits from WDM and moving-periodogram powers.
- Posterior PSD quantiles, coherence summaries, and diagnostic plots.

Install
-------

For development, use the repository virtual environment:

.. code-block:: bash

   source .venv/bin/activate
   python -m pip install -e '.[dev]'

For package use:

.. code-block:: bash

   python -m pip install LogPSplinePSD

For the optional time-varying Meyer WDM adapter (``wdm-transform`` 1.x):

.. code-block:: bash

   python -m pip install 'LogPSplinePSD[wdm]'

WDM 1.x uses energy-preserving coefficients, unlike the legacy raw 0.6
Meyer convention. Recompute cached WDM powers and convert any fixed
reference/truth into the new coefficient-variance units. See the
`power reference guide <https://nz-gravity.github.io/LogPSplinePSD/power-reference.html>`_.

Five-Minute Example
-------------------

.. code-block:: python

   from log_psplines import StationaryConfig, fit
   from log_psplines.example_datasets import VARMAData

   data = VARMAData.ar(order=4, n_samples=8192, fs=64.0, seed=7)

   result = fit(
       data.ts,
       StationaryConfig(
           n_knots=16,
           knot_kwargs={"method": "density"},
           vi_steps=200,
           n_warmup=100,
           n_samples=200,
           rng_key=7,
           true_psd=data.get_true_psd(),
       ),
   )

   frequency = result.frequency
   psd_draws = result.psd

Next Steps
----------

- Follow the `univariate example <docs/examples/univar-example.ipynb>`_.
- Explore the `multivariate example <docs/examples/multivariate-example.ipynb>`_.
- Try the `time-varying example <docs/examples/timevarying-example.ipynb>`_.
- Fit PSDs and complex cross-spectra with the `multivariate time-varying example <docs/examples/multivariate-timevarying-example.ipynb>`_.
- Run the `LISA case studies <https://nz-gravity.github.io/logpsplines_lisa_case_studies/>`_ for nonstationary A-channel noise, correlated XYZ inference, and seven-day evolving XYZ spline recovery with gaps.
- Read the `spectral conventions <docs/conventions.rst>`_.


Architecture
------------

See the `development notes <CONTRIBUTING.md>`_ for the shared scalar/matrix
model and time-frequency evaluation. Scalar time-varying power inference is
available through ``fit()``. Multivariate time-varying inference is not yet
implemented.

Documentation
-------------

Build the docs locally with:

.. code-block:: bash

   source .venv/bin/activate
   .venv/bin/jupyter-book build docs

The public docs focus on package usage, configuration, outputs, API reference,
and implementation notes. Domain-specific examples are intentionally kept out of
the main docs for now and can be added later as separate studies.

References
----------

Eilers, P. H. C., & Marx, B. D. (1996). *Flexible smoothing with B-splines and
penalties*. Statistical Science, 11(2), 89-121.

Maturana-Russel, J., & Meyer, R. (2021). *P-spline spectral density estimation
with a discrete penalty*. arXiv:1905.01832.

Vajpeyi, A., Meyer, R., Maturana-Russel, P., & Liu, J. (2026).
*Multivariate Bayesian P-spline estimation of spectral density matrices,
with application to LISA TDI noise*.
Physical Review D, 114, 096026.
`DOI:10.1103/76kf-nqbv <https://doi.org/10.1103/76kf-nqbv>`_.
`arXiv:2607.04833 <https://arxiv.org/abs/2607.04833>`_.

Vajpeyi, A., Mentasti, G., Burke, O., Meyer, R., Maturana-Russel, P., & Baghi, Q. (2026).
*Bayesian Time-Varying Spectral Estimation for LISA with P-Splines*.
`arXiv:2611.19293 <https://arxiv.org/abs/2611.19293>`_.
`DOI:10.48550/arXiv.2611.19293 <https://doi.org/10.48550/arXiv.2611.19293>`_.
