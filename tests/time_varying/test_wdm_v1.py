"""Physical-grid, normalization and pooling contracts for Meyer WDM v1."""

import numpy as np
import pytest

from log_psplines import PowerConfig, TimeSeries, fit
from log_psplines.preprocessing.power_partition import (
    PowerPartition,
    coarse_grain_power,
    mask_power,
    select_power_partition,
)
from log_psplines.preprocessing.wdm import wdm_periodogram

wdm_transform = pytest.importorskip("wdm_transform")


@pytest.mark.parametrize(
    "trim_low,trim_high,nobserved",
    [
        (1, 1, 42),
        (0, 1, 45),
        (1, 0, 45),
        (0, 0, 48),
    ],
)
def test_physical_grid_edges_and_original_row_parity(
    trim_low, trim_high, nobserved
):
    n, nt, dt = 64, 8, 0.25
    x = np.random.default_rng(8).normal(size=n)
    result = wdm_periodogram(
        TimeSeries(x, t=10 + dt * np.arange(n)),
        nt=nt,
        trim_low=trim_low,
        trim_high=trim_high,
    )
    physical = wdm_transform.TimeSeries(x, dt=dt).to_wdm(nt=nt)
    rows = np.arange(1, nt - 1)
    columns = np.arange(trim_low, physical.nf + 1 - trim_high)
    edges = (columns == 0) | (columns == physical.nf)
    expected_count = ~((rows[:, None] % 2 == 1) & edges[None, :])
    assert result.counts.sum() == nobserved
    np.testing.assert_array_equal(result.counts, expected_count)
    np.testing.assert_allclose(
        result.power, np.asarray(physical.grid)[0][np.ix_(rows, columns)] ** 2
    )
    np.testing.assert_allclose(result.frequency, physical.freq_grid[columns])
    np.testing.assert_allclose(
        result.time, physical.time_grid[rows] / physical.duration
    )
    assert result.units == "WDM Meyer v1 coefficient variance"
    # A measured zero is not a structurally missing cell.
    zero = wdm_periodogram(
        TimeSeries(np.zeros(n)),
        nt=nt,
        trim_low=trim_low,
        trim_high=trim_high,
    )
    np.testing.assert_array_equal(zero.power, 0)
    np.testing.assert_array_equal(zero.counts, expected_count)


@pytest.mark.parametrize("n,nt", [(32, 4), (64, 8), (128, 16)])
def test_white_covariance_absolute_power_and_parseval(n, nt):
    # Summing squared transforms of an orthonormal basis evaluates the exact
    # expected power for unit covariance, with no Monte Carlo uncertainty.
    opts = dict(nt=nt, trim_time=0, trim_low=0, trim_high=0)
    total = 0
    for x in np.eye(n):
        result = wdm_periodogram(TimeSeries(x), **opts)
        assert result.counts.sum() == n
        np.testing.assert_allclose(result.power.sum(), 1, atol=1e-10)
        total = total + result.power
    np.testing.assert_allclose(total, result.counts, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("nyquist", [False, True])
def test_dc_and_nyquist_tones_are_not_interleaved(nyquist):
    n = 64
    x = (-1.0) ** np.arange(n) if nyquist else np.ones(n)
    data = wdm_periodogram(
        TimeSeries(x), nt=8, trim_time=0, trim_low=0, trim_high=0
    )
    expected = np.zeros(9)
    expected[-1 if nyquist else 0] = n
    np.testing.assert_allclose(data.power.sum(axis=0), expected, atol=1e-10)


def test_endpoint_masks_reach_public_fit():
    data = wdm_periodogram(
        TimeSeries(np.random.default_rng(16).normal(size=64)),
        nt=8,
        trim_low=0,
        trim_high=0,
    )
    result = fit(
        data,
        PowerConfig(
            n_interior_knots_time=2,
            n_interior_knots_freq=2,
            n_warmup=3,
            n_samples=3,
            seed=1,
            progress_bar=False,
        ),
    )
    np.testing.assert_array_equal(result.observed_data.counts, data.counts)
    assert result.metadata["units"] == data.units
    assert np.isfinite(result.psd).all()
    assert np.all(result.psd > 0)


def test_trimmed_endpoint_and_gap_pooling_contract():
    series = TimeSeries(np.random.default_rng(4).normal(size=64))
    interior = wdm_periodogram(series, nt=8)
    edges = wdm_periodogram(series, nt=8, trim_low=0, trim_high=0)

    def choose(data):
        return select_power_partition(
            np.zeros_like(data.power),
            data.time,
            counts=data.counts,
            time_bin=3,
            max_frequency_bin=2,
            max_log_range=0.1,
        )

    np.testing.assert_array_equal(choose(interior).time_starts, [0, 3])
    # The generic helper conservatively splits alternating edge masks.
    np.testing.assert_array_equal(choose(edges).time_starts, np.arange(6))
    # Explicit pooling is valid with known gap-free support.
    pooled = coarse_grain_power(edges, PowerPartition([0, 3], [0, 1, 8]))
    np.testing.assert_array_equal(pooled.counts[:, [0, -1]], [[1, 1], [2, 2]])
    np.testing.assert_allclose(pooled.power.sum(), edges.power.sum())
    np.testing.assert_allclose(pooled.counts.sum(), edges.counts.sum())
    # Do not relax mask boundaries for actual missing measurements.
    mask = np.ones_like(interior.power, dtype=bool)
    mask[2, :] = False
    gapped = mask_power(interior, mask)
    np.testing.assert_array_equal(choose(gapped).time_starts, [0, 2, 3])
    pooled_gap = coarse_grain_power(gapped, choose(gapped))
    np.testing.assert_array_equal(pooled_gap.counts[1], 0)
    np.testing.assert_array_equal(pooled_gap.power[1], 0)
