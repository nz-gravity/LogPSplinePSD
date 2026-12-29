Power data with a reference spectrum
====================================

Supply a time-frequency power grid, a fixed reference spectrum, and optional
simulation truth to the public ``fit`` function. The package builds the scalar
tensor-product log-P-spline from ``PowerConfig``. Domain-specific construction
of the reference and truth belongs in the calling analysis.

.. code-block:: python

   import numpy as np

   from log_psplines import PowerConfig, PowerData, PowerPartition, fit

   data = PowerData(
       power=summed_power,
       counts=component_counts,
       time=time_grid,
       frequency=frequency_grid,
       units="WDM coefficient variance",
   )
   config = PowerConfig(
       n_interior_knots_time=8,
       n_interior_knots_freq=12,
       roughness_scale=10.0,
       n_warmup=500,
       n_samples=1000,
   )
   result = fit(
       data,
       config,
       reference=reference_power,
       true_psd=truth_power,
   )
   result.save("results/example")

``reference_power`` and ``truth_power`` must be positive arrays matching the
native ``(time, frequency)`` grid and the units of ``data.power / data.counts``.
The reference is fixed during inference: the spline estimates a smooth log
correction to it. Truth is excluded from the likelihood and used only for
posterior checks and plots. The native reference is restored to every posterior
spectrum draw and truth is retained in ``result.truth`` and the saved NetCDF.

With a ``PowerPartition``, each native power is divided by its own reference
value before pooling. The exact component counts are pooled separately. The
result is reconstructed on the original grid. Use ``reference=None`` for a
free log-P-spline surface, or pass an explicit ``LogPSpline`` or
``ANOVALogPSpline`` model when its basis or decomposition needs to be set by
the caller.

WDM 1.x convention
~~~~~~~~~~~~~~~~~~

Install the optional adapter with ``pip install 'LogPSplinePSD[wdm]'``.
``wdm_periodogram`` uses the energy-preserving Meyer transform in
``wdm-transform>=1.0.0,<2``. For a complete untrimmed grid, summed power
equals time-domain squared amplitude and the total count equals the record
length. Unit-variance white noise has expected power one at each observed
coefficient, not record length.

The adapter unpacks the physical frequency grid (including separate DC and
Nyquist columns). Both endpoints are observed only at even original time
indices, including after trimming. A structural zero has count zero;
a genuinely measured coefficient of value zero has count one.
The default trims one time row at each end and both frequency endpoints.

The adapter returns coefficient-variance powers, not PSD per Hz. Convert
the supplied reference and truth to those same units before calling ``fit``;
the package does not infer a transform calibration from an analytic PSD.
The legacy raw Meyer powers from wdm-transform 0.6 are larger by record
length on the interior. Recompute cached powers, counts, and references
rather than mixing stored legacy arrays with these results. The adapter
records the new convention as ``WDM Meyer v1 coefficient variance`` in
the saved units. Older fixed-version reproduction environments should
remain unchanged.

With default interior-only trimming, adaptive partitions retain ordinary
time pooling and still split at real data gaps and mask changes. If DC or
Nyquist is retained, ``select_power_partition(..., counts=data.counts)``
conservatively splits at every alternating observation-mask change.
For a known gap-free record, an explicit ``PowerPartition`` can pool
these cells while preserving summed powers/counts; for missing data,
keep separate boundaries at genuine gaps. Do not discard the count mask
to make pooling faster.

ANOVA corrections
~~~~~~~~~~~~~~~~~

Set ``PowerConfig(structure="anova", interaction_scale=0.5)`` to use
``log S = log reference + g(f) + eta(t, f)``. The interaction is centered on
the full native time grid. ``roughness_scale`` controls the HalfNormal
smoothing scales; ``interaction_scale`` controls the interaction amplitude.
This uses the same ``fit(data, config, reference=..., true_psd=...)`` call.

External parametric spectra
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a physical model, supply a deterministic JAX function and independent
scalar priors. The package constructs the Bayesian model and power likelihood:

.. code-block:: python

   import jax.numpy as jnp
   from numpyro import distributions as dist
   from log_psplines import ParametricSpectrum

   template = jnp.asarray(reference_power)
   model = ParametricSpectrum(
       spectrum=lambda parameters, section: (
           jnp.exp(parameters["log_scale"]) * template[:, section]
       ),
       priors={"log_scale": dist.Normal(0.0, 0.5)},
       initial_values={"log_scale": 0.0},
   )
   result = fit(data, config, model=model, true_psd=truth_power)

The function returns a positive variance grid matching ``PowerData``.
``(time, frequency, channel)`` powers with ``channels=("sensor_1", "sensor_2")``
use independent channel likelihoods and shared parameters. Off-diagonal
covariances are not fitted. Data, deterministic templates, response projection
and pooling must already agree; ``reference`` and ``partition`` are therefore
not accepted with ``ParametricSpectrum``. Domain-specific physics stays in
external scripts. Scalar tensor and ANOVA models still take scalar powers.

Large-grid results
~~~~~~~~~~~~~~~~~~

``PowerConfig(spectrum_draws=2, spectrum_chunk_size=4)`` retains every
parameter draw but stores only two spectral draws per chain. The 5/50/95
percentiles, arithmetic mean and geometric mean in ``result.spectrum_summary``
use **all** draws, evaluated in frequency chunks. ``result.quantiles()`` and
plots use those summaries. ``result.psd`` and ``result.spectrum`` contain the
preview only. Other percentiles require reconstruction from the saved draws.
The default ``spectrum_draws=None`` retains all spectral draws.

Spline results save their bases and reference in ``result.model_data``.
``log_psplines.models.reconstruction.power_draws_from_basis`` reconstructs all
scalar draws, optionally for a frequency slice. Parametric reconstruction
requires the caller's deterministic function and external model inputs, which
should be saved alongside the result. NetCDF persistence preserves the
separate lengths of posterior chains and spectral previews.
