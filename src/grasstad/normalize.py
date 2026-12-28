from __future__ import annotations

import warnings
from logging import getLogger

import cooler
import numpy as np
import pandas as pd
from cooltools.api.expected import expected_cis

from grasstad.matrix import BandedMatrix
from grasstad.types import ContactInput

LOG = getLogger(__name__)


DEFAULT_PSEUDOCOUNT_QUANTILE = 0.001


def compute_default_pseudocount(contact_input: ContactInput) -> float:
    """Return the low quantile of positive finite counts across selected chromosomes."""
    positive_values: list[np.ndarray] = []
    for chromosome in contact_input.chromosomes:
        values = chromosome.counts.values
        mask = np.isfinite(values) & (values > 0)
        if np.any(mask):
            positive_values.append(values[mask])
    if not positive_values:
        return 1.0
    combined = np.concatenate(positive_values)
    return float(np.quantile(combined, DEFAULT_PSEUDOCOUNT_QUANTILE))


def find_uninformative_bins(counts: BandedMatrix) -> np.ndarray:
    """Mark bins with no finite nonzero observation in the contact band.

    Both the row and column of each band entry are considered because the
    matrix is stored as an upper-triangular band. Padding beyond the chromosome
    boundary is ignored.

    Args:
        counts: Observed contact band for one chromosome.

    Returns:
        Boolean array of length `counts.n_bins`; `True` marks an
        uninformative bin.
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
    return ~informative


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


def log_oe_from_expected(
    counts: BandedMatrix,
    expected: np.ndarray,
    pseudocount: float,
) -> BandedMatrix:
    """Transform a count band to log2((observed + alpha) / (expected + alpha))."""
    if counts.band_width + 1 != expected.size:
        raise ValueError("expected vector length must match band width")
    finite_counts = counts.values[np.isfinite(counts.values)]
    if np.any(finite_counts < 0):
        raise ValueError("contact counts must be nonnegative")

    log_values = np.zeros_like(counts.values, dtype=np.float64)
    valid_expected = np.isfinite(expected) & (expected > 0)
    if np.any(valid_expected):
        observed = counts.values[:, valid_expected]
        finite_observed = np.isfinite(observed)
        safe_observed = np.where(finite_observed, observed, 0.0)
        denominator = expected[valid_expected] + pseudocount
        transformed = np.log2((safe_observed + pseudocount) / denominator[None, :])
        transformed = np.where(finite_observed, transformed, 0.0)
        log_values[:, valid_expected] = transformed

    return BandedMatrix(
        values=log_values,
        n_bins=counts.n_bins,
        band_width=counts.band_width,
    )


def _expected_vectors(contact_input: ContactInput) -> list[np.ndarray]:
    clr = cooler.Cooler(contact_input.cooler_uri)
    view = pd.DataFrame(
        {
            "chrom": [chromosome.info.name for chromosome in contact_input.chromosomes],
            "start": [0 for _ in contact_input.chromosomes],
            "end": [chromosome.info.length for chromosome in contact_input.chromosomes],
            "name": [chromosome.info.name for chromosome in contact_input.chromosomes],
        }
    )
    frame = expected_cis(
        clr,
        view_df=view,
        ignore_diags=0,
        smooth=True,
        aggregate_smoothed=False,
        clr_weight_name=contact_input.weight_name,
        nproc=1,
    )

    if contact_input.balanced:
        smoothed_column = "balanced.avg.smoothed"
        raw_column = "balanced.avg"
    else:
        smoothed_column = "count.avg.smoothed"
        raw_column = "count.avg"
    if smoothed_column not in frame.columns:
        smoothed_column = raw_column

    expected_vectors: list[np.ndarray] = []
    for chromosome in contact_input.chromosomes:
        width = chromosome.counts.band_width + 1
        expected = np.full(width, np.nan, dtype=np.float64)
        mask = (frame["region1"] == chromosome.info.name) & (
            frame["region2"] == chromosome.info.name
        )
        rows = frame.loc[mask]
        for distance, smoothed, raw in zip(
            rows["dist"], rows[smoothed_column], rows[raw_column], strict=True
        ):
            distance_int = int(distance)
            if distance_int >= width:
                continue
            value = smoothed if np.isfinite(smoothed) else raw
            expected[distance_int] = float(value)
        expected_vectors.append(expected)
    return expected_vectors


def normalize_contact_input(
    contact_input: ContactInput,
    *,
    pseudocount: float | None = None,
) -> float:
    """Compute expected P(s) and log2(O/E) bands for all selected chromosomes."""
    if pseudocount is None:
        alpha = compute_default_pseudocount(contact_input)
    else:
        if not np.isfinite(pseudocount) or pseudocount <= 0:
            raise ValueError("pseudocount must be a positive finite number")
        alpha = float(pseudocount)

    LOG.info("Computing expected P(s) for %d chromosome(s)", len(contact_input.chromosomes))
    LOG.info("Using pseudocount %g", alpha)
    expected_vectors = _expected_vectors(contact_input)
    invalid_distances = 0
    for chromosome, expected in zip(contact_input.chromosomes, expected_vectors, strict=True):
        in_range = np.arange(expected.size) < chromosome.info.n_bins
        invalid = in_range & ~(np.isfinite(expected) & (expected > 0))
        invalid_distances += int(np.sum(invalid))
        chromosome.expected = expected
        chromosome.log_oe = log_oe_from_expected(
            chromosome.counts,
            expected,
            alpha,
        )

    LOG.debug("Expected P(s) missing or nonpositive at %d distance(s)", invalid_distances)
    if invalid_distances:
        warnings.warn(
            "expected P(s) is missing or nonpositive at "
            f"{invalid_distances} distance(s); using neutral log2(O/E) = 0 there",
            UserWarning,
            stacklevel=2,
        )
    LOG.info("Computed log2(O/E) for %d chromosome(s)", len(contact_input.chromosomes))
    return alpha
