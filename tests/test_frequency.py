from __future__ import annotations

import numpy as np
import pytest

from grasstad.frequency import (
    DEFAULT_NOISE_SCALE,
    fill_missing_diagonal_mean,
    find_informative_bins,
    frequency_zscore,
)
from grasstad.matrix import BandedMatrix


def test_find_informative_bins_detects_zero_and_nan_bins() -> None:
    values = np.array(
        [
            [1.0, 0.0, 0.0, 2.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=4, band_width=4)

    informative = find_informative_bins(counts)

    assert informative.tolist() == [True, False, False, True]


def test_find_informative_bins_ignores_band_padding() -> None:
    values = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 7.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=2)

    informative = find_informative_bins(counts)

    assert informative.tolist() == [True, True, False]


def test_find_informative_bins_uses_column_entries() -> None:
    values = np.array(
        [
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=3)

    informative = find_informative_bins(counts)

    assert informative.tolist() == [True, True, False]


def test_find_informative_bins_handles_single_bin() -> None:
    counts = BandedMatrix(
        values=np.array([[0.0, 1.0]], dtype=np.float64),
        n_bins=1,
        band_width=1,
    )

    informative = find_informative_bins(counts)

    assert informative.tolist() == [False]
    assert informative.dtype == np.bool_


def test_fill_missing_diagonal_mean_uses_valid_diagonal_values() -> None:
    values = np.array(
        [
            [np.nan, 2.0, np.nan, 1.0],
            [4.0, 2.0, 7.0, 5.0],
            [6.0, np.nan, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=3)

    filled = fill_missing_diagonal_mean(counts)

    assert filled.n_bins == counts.n_bins
    assert filled.band_width == counts.band_width
    assert filled.values[0, 0] == pytest.approx(5.0)
    assert filled.values[0, 1] == pytest.approx(2.0)
    assert filled.values[0, 2] == 0.0
    assert filled.values[1, 0] == pytest.approx(4.0)
    assert filled.values[1, 1] == pytest.approx(2.0)
    assert filled.values[2, 0] == pytest.approx(6.0)
    assert np.isnan(counts.values[0, 0])


def test_frequency_zscore_uses_additive_noise_variance() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    frequency = BandedMatrix(values=values, n_bins=3, band_width=2)

    scores = frequency_zscore(frequency, noise_scale=0.5)

    sigma_1 = float(np.std(values[:2, 1]))
    tau = 0.5 * sigma_1
    diagonal_0 = values[:3, 0]
    mean_0 = float(np.mean(diagonal_0))
    sigma_0 = float(np.sqrt(np.var(diagonal_0) + tau * tau))
    assert scores.values[0, 0] == pytest.approx((1.0 - mean_0) / sigma_0)
    assert scores.values[1, 0] == pytest.approx((4.0 - mean_0) / sigma_0)
    assert scores.values[2, 0] == pytest.approx((6.0 - mean_0) / sigma_0)

    diagonal_1 = values[:2, 1]
    mean_1 = float(np.mean(diagonal_1))
    sigma_1_eff = float(np.sqrt(np.var(diagonal_1) + tau * tau))
    assert scores.values[0, 1] == pytest.approx((2.0 - mean_1) / sigma_1_eff)
    assert scores.values[1, 1] == pytest.approx((5.0 - mean_1) / sigma_1_eff)
    assert scores.values[0, 2] == 0.0


def test_frequency_zscore_zero_noise_scale_standardizes_each_diagonal() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    frequency = BandedMatrix(values=values, n_bins=3, band_width=2)

    scores = frequency_zscore(frequency, noise_scale=0.0)

    assert np.mean(scores.values[:3, 0]) == pytest.approx(0.0)
    assert np.std(scores.values[:3, 0]) == pytest.approx(1.0)
    assert np.mean(scores.values[:2, 1]) == pytest.approx(0.0)
    assert np.std(scores.values[:2, 1]) == pytest.approx(1.0)
    assert scores.values[0, 2] == 0.0


def test_frequency_zscore_masks_cells_from_uninformative_bins() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    frequency = BandedMatrix(values=values, n_bins=3, band_width=2)
    informative = np.array([True, False, True], dtype=bool)

    scores = frequency_zscore(frequency, informative=informative, noise_scale=0.5)

    # Diagonal 0 has only bins 0 and 2: [1, 6].
    assert scores.values[0, 0] == pytest.approx(-1.0)
    assert scores.values[1, 0] == 0.0
    assert scores.values[2, 0] == pytest.approx(1.0)
    # Both distance-1 cells touch the uninformative bin 1.
    assert scores.values[0, 1] == 0.0
    assert scores.values[1, 1] == 0.0
    # The distance-2 cell connects informative bins 0 and 2 and has zero variance.
    assert scores.values[0, 2] == 0.0


def test_frequency_zscore_is_scale_covariant() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    scaled_values = values * 7.0
    frequency = BandedMatrix(values=values, n_bins=3, band_width=2)
    scaled = BandedMatrix(values=scaled_values, n_bins=3, band_width=2)

    scores = frequency_zscore(frequency, noise_scale=0.5)
    scaled_scores = frequency_zscore(scaled, noise_scale=0.5)

    assert np.allclose(scores.values, scaled_scores.values)


def test_frequency_zscore_does_not_depend_on_band_extent() -> None:
    values = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 0.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    extended_values = np.zeros((3, 4), dtype=np.float64)
    extended_values[:, :3] = values
    frequency = BandedMatrix(values=values, n_bins=3, band_width=2)
    extended = BandedMatrix(values=extended_values, n_bins=3, band_width=3)

    scores = frequency_zscore(frequency, noise_scale=0.5)
    extended_scores = frequency_zscore(extended, noise_scale=0.5)

    assert np.allclose(scores.values, extended_scores.values[:, :3])


def test_frequency_zscore_constant_diagonal_is_neutral() -> None:
    values = np.full((4, 3), 2.0, dtype=np.float64)
    frequency = BandedMatrix(values=values, n_bins=4, band_width=2)

    scores = frequency_zscore(frequency, noise_scale=DEFAULT_NOISE_SCALE)

    assert np.all(scores.values == 0.0)


def test_frequency_zscore_rejects_invalid_noise_scale() -> None:
    frequency = BandedMatrix(
        values=np.ones((3, 2), dtype=np.float64),
        n_bins=3,
        band_width=1,
    )

    for noise_scale in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="noise_scale"):
            frequency_zscore(frequency, noise_scale=noise_scale)


def test_frequency_zscore_rejects_invalid_informative_mask() -> None:
    frequency = BandedMatrix(
        values=np.ones((3, 2), dtype=np.float64),
        n_bins=3,
        band_width=1,
    )

    with pytest.raises(ValueError, match="informative"):
        frequency_zscore(frequency, informative=np.array([True, False]))
    with pytest.raises(ValueError, match="boolean"):
        frequency_zscore(frequency, informative=np.array([1, 0, 1]))
