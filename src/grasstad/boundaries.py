"""Candidate boundary detection across window scales.

Score and minima arrays have shape `(n_bins, max_size)`. Column `window - 1`
holds values for window half-width `window`, and rows are bin indices. Row `0`
and row `n_bins - 1` are chromosome endpoint bins.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from logging import getLogger

import numpy as np
from numba import njit

from grasstad.matrix import BandedMatrix, masked_prefixes

LOG = getLogger(__name__)
DEFAULT_ORIENTATION_THRESHOLD = 0.05


@dataclass
class _BoundaryCluster:
    representative: int
    orientation: int  # 1 closing, -1 opening, 0 neutral/wildcard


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
    value_prefix: np.ndarray,
    weight_prefix: np.ndarray,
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
            row0 = boundary - left_width
            row1 = boundary - 1
            col0 = boundary + 1
            col1 = boundary + right_width
            total = _upper_rectangle_sum(
                value_prefix,
                n_bins,
                band_width,
                row0,
                row1,
                col0,
                col1,
            )
            count = _upper_rectangle_sum(
                weight_prefix,
                n_bins,
                band_width,
                row0,
                row1,
                col0,
                col1,
            )
            if count > 0.0:
                scores[boundary, window - 1] = total / count
            else:
                scores[boundary, window - 1] = np.nan
    return scores


def _validate_informative(
    n_bins: int,
    informative: np.ndarray | None,
) -> np.ndarray:
    if informative is None:
        return np.ones(n_bins, dtype=np.bool_)

    mask = np.asarray(informative)
    if mask.ndim != 1 or mask.shape[0] != n_bins:
        raise ValueError("informative must be a 1D array with length n_bins")
    if mask.dtype != np.bool_:
        raise ValueError("informative must be a boolean array")
    return mask


def _scale_positions(
    scores: np.ndarray,
    informative: np.ndarray,
) -> list[np.ndarray]:
    n_bins, n_scales = scores.shape
    if n_bins <= 2:
        return [np.empty(0, dtype=np.int64) for _ in range(n_scales)]

    eligible = informative[1 : n_bins - 1, None] & np.isfinite(scores[1 : n_bins - 1, :])
    return [
        (np.flatnonzero(eligible[:, scale_index]) + 1).astype(np.int64)
        for scale_index in range(n_scales)
    ]


@njit(cache=True)
def _scale_sigmas_kernel(
    scores: np.ndarray,
    informative: np.ndarray,
) -> np.ndarray:
    n_bins, n_scales = scores.shape
    sigmas = np.zeros(n_scales, dtype=np.float64)

    for scale_index in range(n_scales):
        difference_count = 0
        total = 0.0
        total_sq = 0.0
        previous = 0.0
        has_previous = False
        for boundary in range(1, n_bins - 1):
            if not informative[boundary] or not np.isfinite(scores[boundary, scale_index]):
                continue
            value = scores[boundary, scale_index]
            if has_previous:
                difference = value - previous
                total += difference
                total_sq += difference * difference
                difference_count += 1
            previous = value
            has_previous = True
        if difference_count < 1:
            continue
        mean = total / difference_count
        variance = total_sq / difference_count - mean * mean
        if variance < 0.0:
            variance = 0.0
        sigmas[scale_index] = np.sqrt(variance)
    return sigmas


@njit(cache=True)
def _scale_minima_kernel(
    scores: np.ndarray,
    minima_rank_radius: int,
    minima_prominence: float,
    informative: np.ndarray,
) -> np.ndarray:
    n_bins, n_scales = scores.shape
    minima = np.zeros((n_bins, n_scales), dtype=np.bool_)
    if n_bins < 3:
        return minima

    sigmas = _scale_sigmas_kernel(scores, informative)
    positions = np.empty(n_bins, dtype=np.int64)
    for scale_index in range(n_scales):
        sigma = sigmas[scale_index]
        if sigma == 0.0:
            continue
        n_positions = 0
        for boundary in range(1, n_bins - 1):
            if informative[boundary] and np.isfinite(scores[boundary, scale_index]):
                positions[n_positions] = boundary
                n_positions += 1
        if n_positions < 2:
            continue

        threshold = minima_prominence * sigma
        for rank in range(n_positions):
            boundary = positions[rank]
            low = max(0, rank - minima_rank_radius)
            high = min(n_positions - 1, rank + minima_rank_radius)
            value = scores[boundary, scale_index]
            strict = True
            for other_rank in range(low, high + 1):
                if other_rank != rank and value >= scores[positions[other_rank], scale_index]:
                    strict = False
                    break
            if not strict:
                continue
            max_value = value
            for other_rank in range(low, high + 1):
                other_value = scores[positions[other_rank], scale_index]
                if other_value > max_value:
                    max_value = other_value
            if max_value - value >= threshold:
                minima[boundary, scale_index] = True
    return minima


def compute_boundary_scores(
    frequency: BandedMatrix,
    max_size: int,
    informative: np.ndarray | None = None,
) -> np.ndarray:
    """Compute valid-cell average contact-frequency flanking scores.

    A block cell is valid only when both of its endpoint bins are informative.
    The score is the mean of valid cells in the center-skipped block. A block
    with no valid cells has an undefined (`NaN`) score. The boundary bin itself
    is excluded from both flanks. Rows `0` and `n_bins - 1` are chromosome
    endpoints and have zero scores.

    Args:
        frequency: Observed contact-frequency band for one chromosome.
        max_size: Maximum window half-width in bins.
        informative: Optional boolean mask of length `n_bins`; `False` masks
            cells with that endpoint bin from both sums and counts. If omitted,
            all band cells are valid.

    Returns:
        2D array with shape `(n_bins, max_size)`; column `window - 1` holds
        boundary scores for window half-width `window`.
    """
    mask = _validate_informative(frequency.n_bins, informative)
    value_prefix, weight_prefix = masked_prefixes(frequency, mask)
    return _boundary_scores_kernel(
        value_prefix.prefix,
        weight_prefix.prefix,
        frequency.n_bins,
        frequency.band_width,
        int(max_size),
    )


def compute_boundary_orientation(
    frequency: BandedMatrix,
    minima: np.ndarray,
    informative: np.ndarray | None = None,
) -> np.ndarray:
    """Compare upstream and downstream diagonal block means at boundary minima.

    For a local minimum at boundary `i` and window `w`, the upstream block is
    `[i - w_L, i - 1]` and the downstream block is `[i + 1, i + w_R]`, with
    widths clipped at chromosome edges. The signed asymmetry
    `(A - B) / (A + B)` is positive for immediately closing boundaries and
    negative for opening boundaries. Means use only valid cells whose endpoint
    bins are informative. Undefined, empty, and non-minimum entries are zero.

    Args:
        frequency: Observed contact-frequency band for one chromosome.
        minima: Boolean local-minima array with shape
            `(frequency.n_bins, n_scales)`.
        informative: Optional boolean mask of length `frequency.n_bins`; `False`
            masks cells touching that bin from sums and counts.

    Returns:
        Float array with the same shape as `minima`, containing signed
        asymmetry at local minima and zero elsewhere.
    """
    mask = _validate_informative(frequency.n_bins, informative)
    minima_array = np.asarray(minima)
    if minima_array.ndim != 2:
        raise ValueError("minima must be a 2D array")
    if minima_array.shape[0] != frequency.n_bins:
        raise ValueError("minima row count must match n_bins")

    orientation = np.zeros(minima_array.shape, dtype=np.float64)
    value_prefix, weight_prefix = masked_prefixes(frequency, mask)
    n_bins = frequency.n_bins

    for scale_index in range(minima_array.shape[1]):
        window = scale_index + 1
        for boundary_value in np.flatnonzero(minima_array[:, scale_index]):
            boundary = int(boundary_value)
            if boundary <= 0 or boundary >= n_bins - 1:
                continue

            left_width = min(boundary, window)
            right_width = min(n_bins - 1 - boundary, window)
            upstream_start = boundary - left_width
            upstream_end = boundary - 1
            downstream_start = boundary + 1
            downstream_end = boundary + right_width

            upstream_count = weight_prefix.diagonal_block_sum(upstream_start, upstream_end)
            downstream_count = weight_prefix.diagonal_block_sum(downstream_start, downstream_end)
            if upstream_count <= 0.0 or downstream_count <= 0.0:
                continue

            upstream_sum = value_prefix.diagonal_block_sum(upstream_start, upstream_end)
            downstream_sum = value_prefix.diagonal_block_sum(downstream_start, downstream_end)
            upstream_mean = upstream_sum / upstream_count
            downstream_mean = downstream_sum / downstream_count
            total = upstream_mean + downstream_mean
            if not np.isfinite(total) or total == 0.0:
                continue
            orientation[boundary, scale_index] = (upstream_mean - downstream_mean) / total

    return orientation


def find_scale_minima(
    scores: np.ndarray,
    minima_rank_radius: int,
    minima_prominence: float,
    informative: np.ndarray | None = None,
) -> np.ndarray:
    """Find significant local minima for every window-scale column.

    The standard deviation and local neighborhoods are computed over eligible
    internal bins with finite scores in each scale. An undefined score is never
    a minimum and does not enter sigma. Endpoint bins are never local minima
    here; they are added separately when building pairs.

    Args:
        scores: 2D array with shape `(n_bins, max_size)`, where column
            `window - 1` holds scores for window half-width `window`.
        minima_rank_radius: Neighborhood half-width in eligible boundary ranks.
        minima_prominence: Minimum prominence in standard deviations.
        informative: Optional boolean mask of length `n_bins`; `False` excludes
            a bin from sigma estimation and local-minimum detection. If omitted,
            all internal bins with finite scores are eligible.

    Returns:
        Boolean array with shape `(n_bins, max_size)` marking internal local minima.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D array")
    mask = _validate_informative(scores.shape[0], informative)
    return _scale_minima_kernel(
        np.ascontiguousarray(scores, dtype=np.float64),
        int(minima_rank_radius),
        float(minima_prominence),
        mask,
    )


def _singleton_cluster_map(candidate_bins: Sequence[int], n_bins: int) -> dict[int, int]:
    bins = sorted({*candidate_bins, 0, n_bins - 1})
    return {boundary: cluster_id for cluster_id, boundary in enumerate(bins)}


def _nearest_compatible_cluster(
    clusters: Sequence[_BoundaryCluster],
    representatives: Mapping[int, int],
    boundary: int,
    orientation: int,
    radius: int,
) -> int | None:
    """Return the nearest cluster index compatible with a candidate orientation."""
    for distance in range(radius + 1):
        offsets = (0,) if distance == 0 else (-distance, distance)
        compatible_cluster_ids = []
        for offset in offsets:
            cluster_id = representatives.get(boundary + offset)
            if cluster_id is None:
                continue
            cluster_orientation = clusters[cluster_id].orientation
            if orientation != 0 and cluster_orientation != 0 and orientation != cluster_orientation:
                continue
            compatible_cluster_ids.append(cluster_id)
        if compatible_cluster_ids:
            return min(compatible_cluster_ids)
    return None


def cluster_boundary_candidates(
    scores: np.ndarray,
    minima: np.ndarray,
    orientation: np.ndarray,
    minima_rank_radius: int,
    radius: int,
    informative: np.ndarray | None = None,
    orientation_threshold: float = DEFAULT_ORIENTATION_THRESHOLD,
) -> dict[int, int]:
    """Label nearby boundary candidates with orientation-aware boundary clusters.

    Each local minimum gets a per-scale label from its signed flank asymmetry:
    closing above `orientation_threshold`, opening below `-orientation_threshold`,
    and neutral otherwise. Per-scale labels are combined into closing, opening,
    or wildcard per bin, where wildcard is used when ambiguous or only neutral
    labels occur.

    Candidates are processed by descending support, descending maximum
    prominence, then ascending bin index. In this order, a candidate greedily
    joins the nearest representative within `radius` when compatible with the
    cluster orientation. Wildcard candidates join any cluster without changing
    its orientation, while closing/opening candidates join only matching or
    still-neutral clusters and promote a neutral cluster. Boundaries are never
    removed.

    Args:
        scores: 2D boundary score array with shape `(n_bins, n_scales)`.
        minima: Boolean local-minima array with the same shape as `scores`.
        orientation: Signed flank asymmetry array with the same shape.
        minima_rank_radius: Neighborhood half-width in eligible boundary ranks.
        radius: Maximum bin distance for assigning a cluster member.
        informative: Optional boolean mask of length `n_bins`; `False` excludes
            a bin from eligible positions used for prominence and sigma.
        orientation_threshold: Minimum absolute asymmetry for a strong
            opening/closing label.

    Returns:
        Mapping from candidate bin index to cluster ID. All local-minimum bins
        and chromosome endpoints are included with one cluster ID per bin.
    """
    if scores.ndim != 2 or minima.ndim != 2 or orientation.ndim != 2:
        raise ValueError("scores, minima, and orientation must be 2D arrays")
    if scores.shape != minima.shape or scores.shape != orientation.shape:
        raise ValueError("scores, minima, and orientation must have the same shape")
    if not np.isfinite(orientation_threshold) or orientation_threshold < 0:
        raise ValueError("orientation_threshold must be a nonnegative finite number")

    n_bins = scores.shape[0]
    mask = _validate_informative(n_bins, informative)
    candidate_bins = [
        int(boundary)
        for boundary in np.flatnonzero(np.any(minima, axis=1))
        if 0 < boundary < n_bins - 1
    ]
    if n_bins <= 0:
        return {}
    if radius <= 0 or n_bins < 3 or not candidate_bins:
        return _singleton_cluster_map(candidate_bins, n_bins)

    scores_array = np.ascontiguousarray(scores, dtype=np.float64)
    orientation_array = np.ascontiguousarray(orientation, dtype=np.float64)
    sigmas = _scale_sigmas_kernel(scores_array, mask)
    positions_by_scale = _scale_positions(scores_array, mask)

    # Tuple of (negative support, negative max prominence, bin, orientation) for
    # priority-ordering of candidates.
    candidates: list[tuple[int, float, int, int]] = []
    for boundary in candidate_bins:
        eligible_scales: list[tuple[int, np.ndarray, int]] = []
        for scale_value in np.flatnonzero(minima[boundary]):
            scale_index = int(scale_value)
            positions = positions_by_scale[scale_index]
            rank = int(np.searchsorted(positions, boundary))
            if rank < positions.size and positions[rank] == boundary:
                eligible_scales.append((scale_index, positions, rank))
        if not eligible_scales:
            continue

        has_closing = False
        has_opening = False
        max_prominence = 0.0
        for scale_index, positions, rank in eligible_scales:
            asymmetry = float(orientation_array[boundary, scale_index])
            if asymmetry >= orientation_threshold:
                has_closing = True
            elif asymmetry <= -orientation_threshold:
                has_opening = True

            sigma = float(sigmas[scale_index])
            if sigma <= 0.0:
                continue
            low = max(0, rank - minima_rank_radius)
            high = min(positions.size - 1, rank + minima_rank_radius)
            neighborhood_positions = positions[low : high + 1]
            neighborhood_max = float(np.max(scores_array[neighborhood_positions, scale_index]))
            prominence = (neighborhood_max - float(scores_array[boundary, scale_index])) / sigma
            if prominence > max_prominence:
                max_prominence = prominence

        if has_closing and not has_opening:
            candidate_orientation = 1
        elif has_opening and not has_closing:
            candidate_orientation = -1
        else:
            candidate_orientation = 0
        candidates.append((-len(eligible_scales), -max_prominence, boundary, candidate_orientation))

    # Cluster candidates in the priority order (first one becomes the
    # representative).
    candidates.sort()
    clusters: list[_BoundaryCluster] = []
    representatives: dict[int, int] = {}
    mapping: dict[int, int] = {}
    for _, _, boundary, candidate_orientation in candidates:
        cluster_id = _nearest_compatible_cluster(
            clusters,
            representatives,
            boundary,
            candidate_orientation,
            radius,
        )
        if cluster_id is None:
            cluster_id = len(clusters)
            clusters.append(_BoundaryCluster(boundary, candidate_orientation))
            representatives[boundary] = cluster_id
        elif clusters[cluster_id].orientation == 0:
            # A strong candidate promotes a neutral cluster; wildcards never change it.
            clusters[cluster_id].orientation = candidate_orientation
        mapping[boundary] = cluster_id

    # Chromosome endpoints map to their own clusters.
    next_cluster_id = len(clusters)
    for endpoint in (0, n_bins - 1):
        if endpoint not in mapping:
            mapping[endpoint] = next_cluster_id
            next_cluster_id += 1
    return mapping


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
    max_neighbor_rank: int = 5,
) -> set[tuple[int, int]]:
    """Mark geometric boundary pairs for one window scale.

    Pairs are not filtered by TAD size; the tree DP enforces minimum and
    maximum emitted interval length.
    """
    if n_bins < 2:
        return set()

    unique_boundaries = sorted({0, n_bins - 1, *(int(value) for value in boundaries)})
    pairs: set[tuple[int, int]] = set()

    def add_pair(left: int, right: int) -> None:
        if left < right:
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


def filter_pairs_by_size(
    pairs: Iterable[tuple[int, int]],
    min_size: int,
    max_size: int,
) -> set[tuple[int, int]]:
    """Keep pairs whose inclusive interval length is within the size range."""
    filtered: set[tuple[int, int]] = set()
    for left, right in pairs:
        length = right - left + 1
        if left < right and min_size <= length <= max_size:
            filtered.add((left, right))
    return filtered


def build_pairs_by_scale(
    minima: np.ndarray,
    n_bins: int,
    max_neighbor_rank: int = 5,
) -> list[set[tuple[int, int]]]:
    """Build geometric boundary pairs separately for each window scale."""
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
                max_neighbor_rank=max_neighbor_rank,
            )
        )
    total_pairs = sum(len(pairs) for pairs in pairs_by_scale)
    LOG.debug("Built %d candidate pairs across %d scale(s)", total_pairs, len(pairs_by_scale))
    return pairs_by_scale


def build_candidate_pairs(
    minima: np.ndarray,
    n_bins: int,
    max_neighbor_rank: int = 5,
) -> set[tuple[int, int]]:
    """Build multi-scale geometric boundary pairs.

    Pairs are marked within each window scale and then combined across scales.
    Size filtering is left to the caller so tree mode can use unfiltered pairs
    for partition fillers and a hidden whole-chromosome root.

    Args:
        minima: Boolean minima array with shape `(n_bins, max_size)`.
        n_bins: Number of bins on the chromosome.
        max_neighbor_rank: Maximum neighbor count for pairing minima at one scale.

    Returns:
        Set of allowed `(left_bin, right_bin)` boundary pairs.
    """
    LOG.debug("Found %d boundary minima", int(np.sum(minima)))
    pairs: set[tuple[int, int]] = set()
    for scale_pairs in build_pairs_by_scale(
        minima,
        n_bins,
        max_neighbor_rank=max_neighbor_rank,
    ):
        pairs.update(scale_pairs)
    LOG.debug("Selected %d candidate pairs", len(pairs))
    return pairs
