"""Optional WDM transform adapter; inference consumes plain powers/counts."""

import numpy as np

from log_psplines.data.spectral import PowerData
from log_psplines.data.timeseries import TimeSeries


def wdm_periodogram(
    series: TimeSeries,
    *,
    nt: int,
    trim_time: int = 1,
    trim_low: int = 1,
    trim_high: int = 1,
) -> PowerData:
    """Transform one channel using the energy-preserving Meyer WDM (v1).

    The result is in coefficient-variance units, not PSD per Hz. The
    physical grid has ``nf + 1`` frequency columns; DC and Nyquist are
    observed only at even original time indices. Structural zeros carry
    zero power and zero count, while measured zeros carry count one.

    Time is divided by the full duration. No automatic cropping, calibration,
    coarse graining or detrending is performed. Keep the default interior
    trimming for adaptive time pooling: retaining an endpoint introduces an
    alternating observation mask, which the generic partition selector
    conservatively treats as a time break. See the power reference guide.
    """
    from wdm_transform import TimeSeries as WDMTimeSeries

    if series.data.shape[1] != 1:
        raise NotImplementedError(
            "WDM inference currently supports one channel"
        )
    n = len(series.data)
    if not isinstance(nt, int) or nt <= 0 or n % nt or nt % 2 or (n // nt) % 2:
        raise ValueError(
            "WDM requires n divisible by nt and both nt and n/nt even"
        )
    for trim in (trim_time, trim_low, trim_high):
        if not isinstance(trim, int) or trim < 0:
            raise ValueError("trimming must use non-negative integers")
    steps = np.diff(series.t)
    if (
        not np.isfinite(series.data).all()
        or steps.size == 0
        or not np.isfinite(steps).all()
        or steps[0] <= 0
        or not np.allclose(steps, steps[0])
    ):
        raise ValueError("WDM requires finite data and uniformly spaced times")
    wdm = WDMTimeSeries(series.data[:, 0], dt=float(steps[0])).to_wdm(nt=nt)
    packed = np.asarray(wdm.coeffs)
    if packed.shape[-2:] != (wdm.nt, wdm.nf):
        raise ValueError(
            "wdm_periodogram requires the packed Meyer layout from "
            "wdm-transform>=1.0.0,<2"
        )
    coeffs = np.asarray(wdm.grid)
    if coeffs.ndim == 3 and coeffs.shape[0] == 1:
        coeffs = coeffs[0]
    if coeffs.shape != (wdm.nt, wdm.nf + 1):
        raise ValueError("unexpected physical Meyer WDM grid shape")
    keep_t = np.arange(trim_time, wdm.nt - trim_time)
    keep_f = np.arange(trim_low, wdm.nf + 1 - trim_high)
    if not keep_t.size or not keep_f.size:
        raise ValueError("WDM trimming leaves an empty grid")
    # Edge support belongs to the original time rows, not trimmed indices
    # or the observed value of the coefficient.
    counts = np.ones((keep_t.size, keep_f.size), dtype=int)
    edge = (keep_f == 0) | (keep_f == wdm.nf)
    counts[np.ix_(keep_t % 2 == 1, edge)] = 0
    power = np.where(counts > 0, coeffs[np.ix_(keep_t, keep_f)] ** 2, 0.0)
    return PowerData(
        power=power,
        counts=counts,
        frequency=np.asarray(wdm.freq_grid)[keep_f],
        time=np.asarray(wdm.time_grid)[keep_t] / wdm.duration,
        units="WDM Meyer v1 coefficient variance",
    )
