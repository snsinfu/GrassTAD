from __future__ import annotations

import numpy as np

from grasstad.matrix import BandedMatrix

DEFAULT_NOISE_SCALE = 0.01


def find_informative_bins(counts: BandedMatrix) -> np.ndarray:
    """Find bins with a finite nonzero observation in the contact band.

    Both the row and column of each band entry are considered because the
    matrix is stored as an upper-triangular band. Padding beyond the chromosome
    boundary is ignored.

    Args:
        counts: Observed contact band for one chromosome.

    Returns:
        Boolean array of length `counts.n_bins`; `True` marks an informative
        bin.
    """
    informative = np.zeros(counts.n_bins, dtype=bool)
    for distance in range(counts.band_width + 1):
        valid_rows = counts.n_bins - distance
        if valid_rows <= 0:
            break
        column = counts.values[:valid_rows, distance]
        nonzero = np.isfinite(column) & (column != 0)
        rows = np.flatnonzero(nonzero)
        if rows.size == 0:
            continue
        informative[rows] = True
        informative[rows + distance] = True
    return informative


def fill_missing_diagonal_mean(counts: BandedMatrix) -> BandedMatrix:
    """Replace non-finite counts with the finite mean of each distance diagonal."""
    values = np.array(counts.values, dtype=np.float64, copy=True)
    for distance in range(counts.band_width + 1):
        valid_rows = counts.n_bins - distance
        if valid_rows <= 0:
            continue
        column = values[:valid_rows, distance]
        finite = np.isfinite(column)
        fill_value = float(np.mean(column[finite])) if np.any(finite) else 0.0
        column[~finite] = fill_value

    return BandedMatrix(
        values=values,
        n_bins=counts.n_bins,
        band_width=counts.band_width,
    )


def frequency_zscore(
    frequency: BandedMatrix,
    informative: np.ndarray | None = None,
    *,
    noise_scale: float = DEFAULT_NOISE_SCALE,
) -> BandedMatrix:
    """Damp and standardize observed frequencies by genomic distance.

    The score uses each diagonal's empirical mean and variance plus an additive
    noise variance `(noise_scale * sigma_1)^2`, where `sigma_1` is the
    population standard deviation of valid entries on distance diagonal 1:

    `Z[i, i+d] = (F[i, i+d] - mean_d) / sqrt(var_d + (noise_scale * sigma_1)^2)`

    Invalid cells defined by `informative`, non-finite cells, and zero-variance
    diagonals receive the neutral score 0.

    Args:
        frequency: Observed contact-frequency band for one chromosome.
        informative: Optional boolean mask of length `frequency.n_bins`.
            A cell is valid only when both endpoint bins are informative.
            If omitted, all finite cells are valid.
        noise_scale: Nonnegative multiplier of `sigma_1` used for the additive
            noise standard deviation. Zero disables damping.

    Returns:
        BandedMatrix of damped standardized frequencies with the same shape as
        `frequency`.
    """
    if not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be a nonnegative finite number")
    if informative is not None:
        mask = np.asarray(informative)
        if mask.ndim != 1 or mask.shape[0] != frequency.n_bins:
            raise ValueError("informative must be a 1D array with length n_bins")
        if mask.dtype != np.bool_:
            raise ValueError("informative must be a boolean array")
    else:
        mask = None

    values = frequency.values
    n_bins = frequency.n_bins
    band_width = frequency.band_width
    means = np.zeros(band_width + 1, dtype=np.float64)
    variances = np.zeros(band_width + 1, dtype=np.float64)
    valid_cells: list[np.ndarray] = []

    for distance in range(band_width + 1):
        valid_rows = n_bins - distance
        if valid_rows <= 0:
            valid_cells.append(np.empty(0, dtype=bool))
            continue
        column = values[:valid_rows, distance]
        valid = np.isfinite(column)
        if mask is not None:
            valid &= mask[:valid_rows] & mask[distance:n_bins]
        valid_cells.append(valid)
        if not np.any(valid):
            continue
        valid_values = column[valid]
        mean = float(np.mean(valid_values))
        means[distance] = mean
        variances[distance] = float(np.mean((valid_values - mean) ** 2))

    sigma_1 = 0.0
    if n_bins >= 2 and band_width >= 1:
        sigma_1 = float(np.sqrt(variances[1]))
    tau = float(noise_scale) * sigma_1

    scores = np.zeros_like(values, dtype=np.float64)
    for distance in range(band_width + 1):
        valid = valid_cells[distance]
        if not np.any(valid):
            continue
        sigma = float(np.sqrt(variances[distance] + tau * tau))
        if not np.isfinite(sigma) or sigma <= 0.0:
            continue
        valid_rows = n_bins - distance
        column = values[:valid_rows, distance]
        scores[:valid_rows, distance][valid] = (
            column[valid] - means[distance]
        ) / sigma

    return BandedMatrix(
        values=scores,
        n_bins=n_bins,
        band_width=band_width,
    )
