"""Candidate boundary detection across window scales.

Score and minima arrays have shape `(n_bins, max_size)`. Column `window - 1`
holds values for window half-width `window`, and rows are bin indices. Row `0`
and row `n_bins - 1` are chromosome endpoint bins.
"""

from __future__ import annotations

from collections.abc import Sequence
from logging import getLogger

import numpy as np
from numba import njit

from grasstad.matrix import BandedMatrix, BandedPrefix

LOG = getLogger(__name__)


@njit(cache=True)
def _prefix_value(
    prefix: np.ndarray,
    n_bins: int,
    band_width: int,
    row: int,
    col: int,
) -> float:
    if row < 0 or col < 0:
        return 0.0
    if row >= n_bins:
        row = n_bins - 1
    if col >= n_bins:
        col = n_bins - 1
    if row > col:
        return float(prefix[col, 0])
    distance = col - row
    if distance > band_width:
        distance = band_width
    return float(prefix[row, distance])


@njit(cache=True)
def _upper_rectangle_sum(
    prefix: np.ndarray,
    n_bins: int,
    band_width: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
) -> float:
    if row0 > row1 or col0 > col1:
        return 0.0
    return (
        _prefix_value(prefix, n_bins, band_width, row1, col1)
        - _prefix_value(prefix, n_bins, band_width, row0 - 1, col1)
        - _prefix_value(prefix, n_bins, band_width, row1, col0 - 1)
        + _prefix_value(prefix, n_bins, band_width, row0 - 1, col0 - 1)
    )


@njit(cache=True)
def _boundary_scores_kernel(
    prefix: np.ndarray,
    n_bins: int,
    band_width: int,
    max_size: int,
) -> np.ndarray:
    scores = np.zeros((n_bins, max_size), dtype=np.float64)
    if n_bins < 3:
        return scores
    for window in range(1, max_size + 1):
        for boundary in range(1, n_bins - 1):
            left_width = min(boundary, window)
            right_width = min(n_bins - boundary - 1, window)
            total = _upper_rectangle_sum(
                prefix,
                n_bins,
                band_width,
                boundary - left_width,
                boundary - 1,
                boundary + 1,
                boundary + right_width,
            )
            scores[boundary, window - 1] = total / (left_width * right_width)
    return scores


@njit(cache=True)
def _scale_sigmas_kernel(scores: np.ndarray) -> np.ndarray:
    n_bins, n_scales = scores.shape
    sigmas = np.zeros(n_scales, dtype=np.float64)
    if n_bins < 3:
        return sigmas

    difference_count = n_bins - 2
    for scale_index in range(n_scales):
        total = 0.0
        total_sq = 0.0
        for index in range(difference_count):
            difference = scores[index + 2, scale_index] - scores[index + 1, scale_index]
            total += difference
            total_sq += difference * difference
        mean = total / difference_count
        variance = total_sq / difference_count - mean * mean
        if variance < 0.0:
            variance = 0.0
        sigmas[scale_index] = np.sqrt(variance)
    return sigmas


@njit(cache=True)
def _scale_minima_kernel(
    scores: np.ndarray,
    lsize: int,
    ldiff: float,
) -> np.ndarray:
    n_bins, n_scales = scores.shape
    minima = np.zeros((n_bins, n_scales), dtype=np.bool_)
    if n_bins < 3:
        return minima

    sigmas = _scale_sigmas_kernel(scores)
    for scale_index in range(n_scales):
        sigma = sigmas[scale_index]
        if sigma == 0.0:
            continue
        threshold = ldiff * sigma

        for boundary in range(1, n_bins - 1):
            low = max(1, boundary - lsize)
            high = min(n_bins - 2, boundary + lsize)
            value = scores[boundary, scale_index]
            strict = True
            for other in range(low, high + 1):
                if other != boundary and value >= scores[other, scale_index]:
                    strict = False
                    break
            if not strict:
                continue
            max_value = value
            for other in range(low, high + 1):
                if scores[other, scale_index] > max_value:
                    max_value = scores[other, scale_index]
            if max_value - value >= threshold:
                minima[boundary, scale_index] = True
    return minima


def compute_boundary_scores(
    frequency: BandedMatrix,
    prefix: BandedPrefix,
    max_size: int,
) -> np.ndarray:
    """Compute average contact-frequency flanking scores for all bins and windows.

    The boundary bin itself is excluded from both flanks. Rows `0` and
    `n_bins - 1` are chromosome endpoints and have zero scores.

    Args:
        frequency: Observed contact-frequency band for one chromosome.
        prefix: Banded prefix sums for `frequency`.
        max_size: Maximum window half-width in bins.

    Returns:
        2D array with shape `(n_bins, max_size)`; column `window - 1` holds
        boundary scores for window half-width `window`.
    """
    if frequency.n_bins != prefix.n_bins or frequency.band_width != prefix.band_width:
        raise ValueError("frequency and prefix dimensions do not match")
    return _boundary_scores_kernel(
        prefix.prefix,
        frequency.n_bins,
        frequency.band_width,
        int(max_size),
    )


def find_scale_minima(
    scores: np.ndarray,
    lsize: int,
    ldiff: float,
) -> np.ndarray:
    """Find significant local minima for every window-scale column.

    Args:
        scores: 2D array with shape `(n_bins, max_size)`, where column
            `window - 1` holds scores for window half-width `window`.
        lsize: Neighborhood half-width in bins.
        ldiff: Minimum prominence in standard deviations.

    Returns:
        Boolean array with shape `(n_bins, max_size)` marking internal local minima.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D array")
    return _scale_minima_kernel(
        np.ascontiguousarray(scores, dtype=np.float64),
        int(lsize),
        float(ldiff),
    )


def merge_close_boundaries(
    scores: np.ndarray,
    minima: np.ndarray,
    lsize: int,
    radius: int,
) -> np.ndarray:
    """Merge nearby boundary minima across scales into representative bins.

    Candidates are prioritized by the number of scales where the bin is a
    minimum, then by maximum normalized prominence. A candidate within
    `radius` bins of an already selected representative is suppressed and its
    minimum flags are transferred to the nearest representative.

    Args:
        scores: 2D array with shape `(n_bins, max_size)`.
        minima: Boolean local-minima array with the same shape as `scores`.
        lsize: Neighborhood half-width used for prominence.
        radius: Maximum bin distance at which two boundaries are merged.

    Returns:
        Boolean minima array with the same shape as `minima`.
    """
    if scores.ndim != 2 or minima.ndim != 2:
        raise ValueError("scores and minima must be 2D arrays")
    if scores.shape != minima.shape:
        raise ValueError("scores and minima must have the same shape")

    merged = np.array(minima, dtype=np.bool_, copy=True)
    if radius <= 0 or not np.any(merged):
        return merged

    n_bins = scores.shape[0]
    if n_bins < 3:
        return merged

    sigmas = _scale_sigmas_kernel(np.ascontiguousarray(scores, dtype=np.float64))
    candidates: list[tuple[int, float, int]] = []
    for boundary in np.flatnonzero(np.any(merged, axis=1)):
        boundary_int = int(boundary)
        support = int(np.count_nonzero(merged[boundary_int]))
        low = max(1, boundary_int - lsize)
        high = min(n_bins - 2, boundary_int + lsize)
        max_prominence = 0.0
        for scale_index in np.flatnonzero(merged[boundary_int]):
            sigma = float(sigmas[int(scale_index)])
            if sigma <= 0.0:
                continue
            neighborhood_max = float(np.max(scores[low : high + 1, int(scale_index)]))
            prominence = (
                neighborhood_max - float(scores[boundary_int, int(scale_index)])
            ) / sigma
            if prominence > max_prominence:
                max_prominence = prominence
        candidates.append((-support, -max_prominence, boundary_int))

    candidates.sort()
    selected: list[tuple[int, int]] = []
    suppressed: list[int] = []
    for _, _, boundary in candidates:
        if any(abs(boundary - representative) <= radius for representative, _ in selected):
            suppressed.append(boundary)
        else:
            selected.append((boundary, len(selected)))

    for boundary in suppressed:
        representative, _ = min(
            selected,
            key=lambda item: (abs(boundary - item[0]), item[1]),
        )
        for scale_index in np.flatnonzero(minima[boundary]):
            merged[representative, int(scale_index)] = True
        merged[boundary, :] = False

    return merged


def scale_boundaries(minima: np.ndarray, scale_index: int, n_bins: int) -> list[int]:
    """Return local minima for one scale plus chromosome endpoint bins."""
    if n_bins <= 0:
        return []
    if n_bins == 1:
        return [0]
    internal = np.flatnonzero(minima[1 : n_bins - 1, scale_index]) + 1
    return [0, *[int(value) for value in internal], n_bins - 1]


def pairs_for_scale(
    boundaries: Sequence[int],
    n_bins: int,
    min_size: int,
    max_size: int,
    max_neighbor_rank: int = 5,
) -> set[tuple[int, int]]:
    """Mark allowed boundary pairs for one window scale."""
    if n_bins < 2:
        return set()

    unique_boundaries = sorted({0, n_bins - 1, *(int(value) for value in boundaries)})
    pairs: set[tuple[int, int]] = set()

    def add_pair(left: int, right: int) -> None:
        if left >= right:
            return
        length = right - left + 1
        if min_size <= length <= max_size:
            pairs.add((left, right))

    count = len(unique_boundaries)
    for index in range(count):
        last = min(count, index + max_neighbor_rank + 1)
        for other_index in range(index + 1, last):
            add_pair(unique_boundaries[index], unique_boundaries[other_index])

    for boundary in unique_boundaries:
        add_pair(0, boundary)
        add_pair(boundary, n_bins - 1)

    return pairs


def build_pairs_by_scale(
    minima: np.ndarray,
    n_bins: int,
    min_size: int,
    max_size: int,
    max_neighbor_rank: int = 5,
) -> list[set[tuple[int, int]]]:
    """Build allowed boundary pairs separately for each window scale."""
    if minima.ndim != 2:
        raise ValueError("minima must be a 2D array")
    if minima.shape[0] != n_bins:
        raise ValueError("minima row count must match n_bins")

    pairs_by_scale: list[set[tuple[int, int]]] = []
    for scale_index in range(minima.shape[1]):
        boundaries = scale_boundaries(minima, scale_index, n_bins)
        pairs_by_scale.append(
            pairs_for_scale(
                boundaries,
                n_bins,
                min_size,
                max_size,
                max_neighbor_rank=max_neighbor_rank,
            )
        )
    total_pairs = sum(len(pairs) for pairs in pairs_by_scale)
    LOG.debug("Built %d candidate pairs across %d scale(s)", total_pairs, len(pairs_by_scale))
    return pairs_by_scale


def build_candidate_pairs(
    minima: np.ndarray,
    n_bins: int,
    min_size: int,
    max_size: int,
    max_neighbor_rank: int = 5,
) -> set[tuple[int, int]]:
    """Build multi-scale candidate boundary pairs.

    Pairs are marked within each window scale and then combined across scales.

    Args:
        minima: Boolean minima array with shape `(n_bins, max_size)`.
        n_bins: Number of bins on the chromosome.
        min_size: Minimum inclusive interval length in bins.
        max_size: Maximum inclusive interval length in bins.
        max_neighbor_rank: Maximum rank difference for pairing minima at one scale.

    Returns:
        Set of allowed `(left_bin, right_bin)` boundary pairs.
    """
    LOG.debug("Found %d boundary minima", int(np.sum(minima)))
    pairs: set[tuple[int, int]] = set()
    for scale_pairs in build_pairs_by_scale(
        minima,
        n_bins,
        min_size,
        max_size,
        max_neighbor_rank=max_neighbor_rank,
    ):
        pairs.update(scale_pairs)
    LOG.debug("Selected %d candidate pairs", len(pairs))
    return pairs
