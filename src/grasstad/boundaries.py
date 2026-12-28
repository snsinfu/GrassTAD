"""Candidate boundary detection across window scales.

Score and minima arrays have shape `(n_bins, max_size)`. Column `window - 1`
holds values for window half-width `window`, and rows are bin indices. Row `0`
and row `n_bins - 1` are chromosome endpoint bins.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from grasstad.matrix import BandedMatrix, BandedPrefix


def compute_boundary_scores(
    log_oe: BandedMatrix,
    prefix: BandedPrefix,
    max_size: int,
) -> np.ndarray:
    """Compute average log2(O/E) flanking scores for all bins and windows.

    Args:
        log_oe: Normalized contact band for one chromosome.
        prefix: Banded prefix sums for `log_oe`.
        max_size: Maximum window half-width in bins.

    Returns:
        2D array with shape `(n_bins, max_size)`; column `window - 1` holds
        boundary scores for window half-width `window`.
    """
    n_bins = log_oe.n_bins
    scores = np.zeros((n_bins, max_size), dtype=np.float64)
    if n_bins < 2:
        return scores

    for window in range(1, max_size + 1):
        for boundary in range(1, n_bins):
            left_width = min(boundary, window)
            right_width = min(n_bins - boundary, window)
            total = prefix.upper_rectangle_sum(
                boundary - left_width,
                boundary - 1,
                boundary,
                boundary + right_width - 1,
            )
            scores[boundary, window - 1] = total / (left_width * right_width)

    return scores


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
    n_bins, n_scales = scores.shape
    minima = np.zeros((n_bins, n_scales), dtype=bool)
    if n_bins < 3:
        return minima

    for scale_index in range(n_scales):
        column = scores[:, scale_index]
        differences = np.diff(column[1:n_bins])
        sigma = float(np.std(differences))
        if sigma == 0.0:
            continue
        threshold = ldiff * sigma

        for boundary in range(1, n_bins - 1):
            low = max(1, boundary - lsize)
            high = min(n_bins - 2, boundary + lsize)
            value = column[boundary]
            neighbors = np.concatenate((column[low:boundary], column[boundary + 1 : high + 1]))
            if neighbors.size == 0 or value >= float(np.min(neighbors)):
                continue
            if float(np.max(column[low : high + 1])) - value < threshold:
                continue
            minima[boundary, scale_index] = True

    return minima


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
    pairs: set[tuple[int, int]] = set()
    for scale_pairs in build_pairs_by_scale(
        minima,
        n_bins,
        min_size,
        max_size,
        max_neighbor_rank=max_neighbor_rank,
    ):
        pairs.update(scale_pairs)
    return pairs
