from __future__ import annotations

import numpy as np
import pytest

from grasstad.boundaries import (
    build_candidate_pairs,
    build_pairs_by_scale,
    cluster_boundary_candidates,
    compute_boundary_orientation,
    compute_boundary_scores,
    filter_pairs_by_size,
    find_scale_minima,
    pairs_for_scale,
    scale_boundaries,
)
from grasstad.matrix import BandedMatrix


def band_from_dense(dense: np.ndarray, band_width: int) -> BandedMatrix:
    n_bins = dense.shape[0]
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(min(band_width + 1, n_bins)):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    return BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)


def test_compute_boundary_scores_matches_dense_blocks() -> None:
    rng = np.random.default_rng(21)
    n_bins = 7
    max_size = 3
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for row in range(n_bins):
        for col in range(row, n_bins):
            value = rng.normal()
            dense[row, col] = value
            dense[col, row] = value

    band = band_from_dense(dense, band_width=2 * max_size)
    scores = compute_boundary_scores(band, max_size=max_size)

    assert scores.shape == (n_bins, max_size)
    assert np.all(scores[0] == 0.0)
    assert np.all(scores[-1] == 0.0)
    for window in range(1, max_size + 1):
        for boundary in range(1, n_bins - 1):
            left_width = min(boundary, window)
            right_width = min(n_bins - boundary - 1, window)
            expected = dense[
                boundary - left_width : boundary,
                boundary + 1 : boundary + 1 + right_width,
            ].mean()
            assert scores[boundary, window - 1] == pytest.approx(expected)


def test_compute_boundary_scores_skips_boundary_bin() -> None:
    n_bins = 5
    max_size = 2
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[1, 2] = dense[2, 1] = 100.0
    dense[2, 3] = dense[3, 2] = 200.0
    dense[1, 3] = dense[3, 1] = 7.0
    band = band_from_dense(dense, band_width=2 * max_size)

    scores = compute_boundary_scores(band, max_size=max_size)

    # Window 1 at boundary 2 uses (1, 3), not contacts involving bin 2.
    assert scores[2, 0] == pytest.approx(7.0)
    # Window 2 at boundary 2 averages rows 0..1 and columns 3..4.
    assert scores[2, 1] == pytest.approx(7.0 / 4.0)


def test_compute_boundary_scores_short_chromosomes() -> None:
    band_two = band_from_dense(np.ones((2, 2)), band_width=2)
    scores_two = compute_boundary_scores(band_two, max_size=2)
    assert np.all(scores_two == 0.0)


def test_compute_boundary_scores_masks_uninformative_bins() -> None:
    rng = np.random.default_rng(22)
    n_bins = 7
    max_size = 3
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for row in range(n_bins):
        for col in range(row, n_bins):
            value = rng.normal()
            dense[row, col] = value
            dense[col, row] = value
    informative = np.array([True, True, False, True, True, False, True], dtype=bool)
    band = band_from_dense(dense, band_width=2 * max_size)

    scores = compute_boundary_scores(band, max_size=max_size, informative=informative)

    for window in range(1, max_size + 1):
        for boundary in range(1, n_bins - 1):
            left_width = min(boundary, window)
            right_width = min(n_bins - boundary - 1, window)
            rows = range(boundary - left_width, boundary)
            cols = range(boundary + 1, boundary + 1 + right_width)
            values = [
                dense[row, col]
                for row in rows
                for col in cols
                if informative[row] and informative[col]
            ]
            expected = float(np.mean(values)) if values else np.nan
            actual = scores[boundary, window - 1]
            if np.isnan(expected):
                assert np.isnan(actual)
            else:
                assert actual == pytest.approx(expected)


def test_compute_boundary_scores_no_valid_block_is_nan() -> None:
    dense = np.ones((5, 5), dtype=np.float64)
    informative = np.array([True, False, True, False, True], dtype=bool)
    band = band_from_dense(dense, band_width=2)

    scores = compute_boundary_scores(band, max_size=1, informative=informative)

    assert np.isnan(scores[2, 0])
    assert scores[1, 0] == pytest.approx(1.0)
    assert scores[3, 0] == pytest.approx(1.0)


def test_compute_boundary_scores_ignores_masked_cell_values() -> None:
    dense = np.ones((7, 7), dtype=np.float64)
    informative = np.ones(7, dtype=bool)
    informative[2] = False
    band = band_from_dense(dense, band_width=4)
    modified_dense = dense.copy()
    modified_dense[2, 4] = modified_dense[4, 2] = 1000.0
    modified = band_from_dense(modified_dense, band_width=4)

    scores = compute_boundary_scores(band, max_size=2, informative=informative)
    modified_scores = compute_boundary_scores(modified, max_size=2, informative=informative)

    assert np.array_equal(scores, modified_scores, equal_nan=True)


def test_compute_boundary_scores_all_informative_matches_unmasked() -> None:
    rng = np.random.default_rng(23)
    dense = np.zeros((8, 8), dtype=np.float64)
    for row in range(8):
        for col in range(row, 8):
            value = rng.normal()
            dense[row, col] = value
            dense[col, row] = value
    band = band_from_dense(dense, band_width=6)
    informative = np.ones(8, dtype=bool)

    unmasked = compute_boundary_scores(band, max_size=3)
    masked = compute_boundary_scores(band, max_size=3, informative=informative)

    assert np.array_equal(unmasked, masked)


def _set_symmetric_block(dense: np.ndarray, start: int, end: int, value: float) -> None:
    dense[start : end + 1, start : end + 1] = value


def test_compute_boundary_orientation_compares_upstream_and_downstream_blocks() -> None:
    n_bins = 9
    max_size = 2
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    _set_symmetric_block(dense, 2, 3, 3.0)
    _set_symmetric_block(dense, 5, 6, 1.0)
    band = band_from_dense(dense, band_width=2 * max_size)
    minima = np.zeros((n_bins, max_size), dtype=bool)
    minima[4, 1] = True

    orientation = compute_boundary_orientation(band, minima)

    assert orientation.shape == (n_bins, max_size)
    assert orientation[4, 1] == pytest.approx((3.0 - 1.0) / (3.0 + 1.0))
    assert np.count_nonzero(orientation) == 1

    reversed_dense = np.zeros_like(dense)
    _set_symmetric_block(reversed_dense, 2, 3, 1.0)
    _set_symmetric_block(reversed_dense, 5, 6, 3.0)
    reversed_band = band_from_dense(reversed_dense, band_width=2 * max_size)
    reversed_orientation = compute_boundary_orientation(reversed_band, minima)
    assert reversed_orientation[4, 1] == pytest.approx(-0.5)


def test_compute_boundary_orientation_masks_uninformative_bins() -> None:
    n_bins = 7
    max_size = 2
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    _set_symmetric_block(dense, 1, 2, 4.0)
    dense[4, 4] = 2.0
    dense[5, 5] = 10.0
    dense[4, 5] = dense[5, 4] = 6.0
    band = band_from_dense(dense, band_width=2 * max_size)
    minima = np.zeros((n_bins, max_size), dtype=bool)
    minima[3, 1] = True

    unmasked = compute_boundary_orientation(band, minima)
    assert unmasked[3, 1] == pytest.approx((4.0 - 6.0) / (4.0 + 6.0))

    informative = np.ones(n_bins, dtype=bool)
    informative[5] = False
    masked = compute_boundary_orientation(band, minima, informative=informative)
    assert masked[3, 1] == pytest.approx((4.0 - 2.0) / (4.0 + 2.0))

    informative[4] = False
    empty_downstream = compute_boundary_orientation(band, minima, informative=informative)
    assert empty_downstream[3, 1] == 0.0


def test_compute_boundary_orientation_uses_clipped_block_means() -> None:
    n_bins = 5
    max_size = 2
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0, 0] = 6.0
    _set_symmetric_block(dense, 2, 3, 2.0)
    band = band_from_dense(dense, band_width=2 * max_size)
    minima = np.zeros((n_bins, max_size), dtype=bool)
    minima[1, 1] = True

    orientation = compute_boundary_orientation(band, minima)

    assert orientation[1, 1] == pytest.approx((6.0 - 2.0) / (6.0 + 2.0))


def test_compute_boundary_orientation_handles_zero_sum_and_endpoints() -> None:
    n_bins = 5
    max_size = 2
    band = band_from_dense(np.zeros((n_bins, n_bins)), band_width=2 * max_size)
    minima = np.zeros((n_bins, max_size), dtype=bool)
    minima[0, 0] = True
    minima[2, 0] = True
    minima[-1, 1] = True

    orientation = compute_boundary_orientation(band, minima)

    assert np.all(orientation == 0.0)


def test_compute_boundary_orientation_validates_inputs() -> None:
    band = band_from_dense(np.ones((5, 5)), band_width=4)
    with pytest.raises(ValueError, match="2D"):
        compute_boundary_orientation(band, np.zeros(5, dtype=bool))
    with pytest.raises(ValueError, match="row count"):
        compute_boundary_orientation(band, np.zeros((4, 2), dtype=bool))
    with pytest.raises(ValueError, match="length n_bins"):
        compute_boundary_orientation(band, np.zeros((5, 2), dtype=bool), informative=np.ones(4))
    with pytest.raises(ValueError, match="boolean"):
        compute_boundary_orientation(
            band,
            np.zeros((5, 2), dtype=bool),
            informative=np.ones(5, dtype=np.int64),
        )


def test_find_scale_minima_detects_depleted_boundary() -> None:
    scores = np.full((11, 1), 10.0)
    scores[5, 0] = 5.0

    minima = find_scale_minima(scores, minima_rank_radius=3, minima_prominence=1.96)

    assert minima.shape == scores.shape
    assert minima[5, 0]
    assert int(np.sum(minima)) == 1
    assert not minima[0, 0]
    assert not minima[10, 0]


def test_find_scale_minima_requires_strict_minimum_and_variance() -> None:
    tied = np.full((11, 1), 10.0)
    tied[5, 0] = 5.0
    tied[6, 0] = 5.0
    minima = find_scale_minima(tied, minima_rank_radius=3, minima_prominence=1.0)
    assert not np.any(minima)

    constant = np.full((11, 1), 4.0)
    assert not np.any(find_scale_minima(constant, minima_rank_radius=3, minima_prominence=1.0))


def test_find_scale_minima_on_block_matrix_with_boundary() -> None:
    n_bins = 9
    dense = np.ones((n_bins, n_bins), dtype=np.float64)
    dense[4:, :4] = -1.0
    dense[:4, 4:] = -1.0
    dense[3, 5] = dense[5, 3] = -2.0
    band = band_from_dense(dense, band_width=6)
    scores = compute_boundary_scores(band, max_size=3)

    minima = find_scale_minima(scores, minima_rank_radius=1, minima_prominence=1.0)
    assert minima[4, 0]
    assert scores[4, 0] < scores[3, 0]


def test_scale_boundaries_and_candidate_pairs() -> None:
    minima = np.zeros((11, 2), dtype=bool)
    minima[3, 0] = True
    minima[7, 0] = True
    minima[5, 1] = True
    minima[8, 1] = True

    assert scale_boundaries(minima, 0, n_bins=11) == [0, 3, 7, 10]
    assert scale_boundaries(minima, 1, n_bins=11) == [0, 5, 8, 10]

    first_scale_pairs = pairs_for_scale([0, 3, 7, 10], n_bins=11)
    assert first_scale_pairs == {
        (0, 3),
        (0, 7),
        (0, 10),
        (3, 7),
        (3, 10),
        (7, 10),
    }

    pairs_by_scale = build_pairs_by_scale(minima, n_bins=11)
    assert pairs_by_scale[0] == first_scale_pairs
    assert (0, 5) in pairs_by_scale[1]
    assert (0, 5) not in pairs_by_scale[0]

    combined = build_candidate_pairs(minima, n_bins=11)
    assert combined == pairs_by_scale[0] | pairs_by_scale[1]


def test_pairs_for_scale_respects_rank_limit_and_unfiltered_endpoint_pairs() -> None:
    boundaries = list(range(11))
    pairs = pairs_for_scale(boundaries, n_bins=11, max_neighbor_rank=2)

    assert (1, 3) in pairs
    assert (1, 4) not in pairs
    assert (0, 4) in pairs
    assert (0, 3) in pairs
    assert (0, 10) in pairs
    assert (0, 1) in pairs
    assert (3, 9) not in pairs


def test_filter_pairs_by_size() -> None:
    pairs = {(0, 1), (0, 3), (0, 10), (3, 7), (7, 10)}

    assert filter_pairs_by_size(pairs, min_size=3, max_size=7) == {
        (0, 3),
        (3, 7),
        (7, 10),
    }


def reference_scale_minima(
    scores: np.ndarray,
    minima_rank_radius: int,
    minima_prominence: float,
    informative: np.ndarray | None = None,
) -> np.ndarray:
    n_bins, n_scales = scores.shape
    minima = np.zeros((n_bins, n_scales), dtype=bool)
    if n_bins < 3:
        return minima
    if informative is None:
        mask = np.ones(n_bins, dtype=bool)
    else:
        mask = np.asarray(informative, dtype=bool)
    for scale_index in range(n_scales):
        eligible = mask[1 : n_bins - 1] & np.isfinite(scores[1 : n_bins - 1, scale_index])
        positions = np.flatnonzero(eligible) + 1
        if positions.size < 2:
            continue
        values = scores[positions, scale_index]
        sigma = float(np.std(np.diff(values)))
        if sigma == 0.0:
            continue
        threshold = minima_prominence * sigma
        for rank, boundary in enumerate(positions):
            low = max(0, rank - minima_rank_radius)
            high = min(positions.size - 1, rank + minima_rank_radius)
            value = values[rank]
            neighbors = np.concatenate((values[low:rank], values[rank + 1 : high + 1]))
            if neighbors.size == 0 or value >= float(np.min(neighbors)):
                continue
            if float(np.max(values[low : high + 1])) - value < threshold:
                continue
            minima[boundary, scale_index] = True
    return minima


def test_numba_scale_minima_matches_reference() -> None:
    rng = np.random.default_rng(42)
    scores = rng.normal(size=(30, 6))
    minima = find_scale_minima(scores, minima_rank_radius=3, minima_prominence=1.5)
    expected = reference_scale_minima(scores, minima_rank_radius=3, minima_prominence=1.5)
    assert np.array_equal(minima, expected)


def test_numba_scale_minima_matches_reference_with_informative_mask() -> None:
    rng = np.random.default_rng(43)
    scores = rng.normal(size=(30, 6))
    informative = rng.random(30) > 0.25
    minima = find_scale_minima(
        scores, minima_rank_radius=3, minima_prominence=1.5, informative=informative
    )
    expected = reference_scale_minima(
        scores, minima_rank_radius=3, minima_prominence=1.5, informative=informative
    )
    assert np.array_equal(minima, expected)


def test_numba_scale_minima_matches_reference_with_non_finite_scores() -> None:
    rng = np.random.default_rng(44)
    scores = rng.normal(size=(30, 6))
    informative = rng.random(30) > 0.25
    scores[4, 0] = np.nan
    scores[11, 2] = np.nan
    scores[17, :] = np.inf

    minima = find_scale_minima(
        scores, minima_rank_radius=3, minima_prominence=1.5, informative=informative
    )
    expected = reference_scale_minima(
        scores, minima_rank_radius=3, minima_prominence=1.5, informative=informative
    )

    assert np.array_equal(minima, expected)
    assert not minima[4, 0]
    assert not minima[11, 2]
    assert not minima[17].any()


def test_find_scale_minima_uses_eligibility_per_scale() -> None:
    scores = np.full((11, 2), 10.0, dtype=np.float64)
    scores[:, 0] = np.linspace(9.0, 11.0, 11)
    scores[5, 0] = np.nan
    scores[5, 1] = 0.0

    minima = find_scale_minima(scores, minima_rank_radius=2, minima_prominence=1.0)

    assert not minima[5, 0]
    assert minima[5, 1]


def test_find_scale_minima_excludes_uninformative_bins_and_sigma() -> None:
    scores = np.full((12, 1), 10.0, dtype=np.float64)
    scores[5, 0] = 0.0
    scores[2, 0] = 1000.0
    scores[9, 0] = 1000.0
    informative = np.ones(12, dtype=bool)
    informative[[2, 9]] = False

    masked = find_scale_minima(
        scores, minima_rank_radius=2, minima_prominence=1.0, informative=informative
    )
    unmasked = find_scale_minima(scores, minima_rank_radius=2, minima_prominence=1.0)

    assert masked[5, 0]
    assert not masked[2].any()
    assert not masked[9].any()
    assert not unmasked[5, 0]


def test_find_scale_minima_validates_informative_mask() -> None:
    scores = np.zeros((5, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="length n_bins"):
        find_scale_minima(
            scores, minima_rank_radius=1, minima_prominence=1.0, informative=np.ones(4, dtype=bool)
        )
    with pytest.raises(ValueError, match="boolean"):
        find_scale_minima(
            scores,
            minima_rank_radius=1,
            minima_prominence=1.0,
            informative=np.ones(5, dtype=np.int64),
        )


def test_cluster_boundary_candidates_groups_compatible_orientations() -> None:
    n_bins = 15
    scores = np.full((n_bins, 1), 10.0, dtype=np.float64)
    for boundary in (2, 4, 6):
        scores[boundary, 0] = 5.0
    minima = np.zeros_like(scores, dtype=bool)
    minima[[2, 4, 6], 0] = True
    orientation = np.zeros_like(scores)
    orientation[2, 0] = 0.3
    orientation[4, 0] = 0.3
    orientation[6, 0] = -0.3

    mapping = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=2,
    )

    assert mapping[2] == mapping[4]
    assert mapping[6] != mapping[2]
    assert set(mapping) == {0, 2, 4, 6, n_bins - 1}


def test_cluster_boundary_candidates_wildcards_do_not_bridge_opposites() -> None:
    n_bins = 11
    scores = np.tile(np.arange(n_bins, dtype=np.float64)[:, None], (1, 2))
    minima = np.zeros((n_bins, 2), dtype=bool)
    minima[3, :] = True
    minima[1, 0] = True
    minima[5, 0] = True
    orientation = np.zeros_like(scores)
    orientation[1, 0] = 0.5
    orientation[5, 0] = -0.5

    mapping = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=2,
    )

    assert mapping[1] == mapping[3]
    assert mapping[5] != mapping[3]


def test_cluster_boundary_candidates_wildcard_does_not_change_strong_cluster() -> None:
    n_bins = 11
    scores = np.tile(np.arange(n_bins, dtype=np.float64)[:, None], (1, 2))
    minima = np.zeros((n_bins, 2), dtype=bool)
    minima[3, :] = True
    minima[1, 0] = True
    minima[5, 0] = True
    orientation = np.zeros_like(scores)
    orientation[3, :] = 0.5
    orientation[5, 0] = -0.5

    mapping = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=2,
    )

    assert mapping[1] == mapping[3]
    assert mapping[5] != mapping[3]


def test_cluster_boundary_candidates_combines_per_scale_labels() -> None:
    n_bins = 11
    scores = np.tile(np.arange(n_bins, dtype=np.float64)[:, None], (1, 2))
    minima = np.zeros((n_bins, 2), dtype=bool)
    minima[3, :] = True
    minima[1, 0] = True
    minima[5, 0] = True
    orientation = np.zeros_like(scores)
    orientation[3, 0] = 0.5
    orientation[3, 1] = -0.5
    orientation[1, 0] = 0.5
    orientation[5, 0] = -0.5

    mapping = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=2,
    )

    assert mapping[1] == mapping[3]
    assert mapping[5] != mapping[3]


def test_cluster_boundary_candidates_classifies_with_threshold() -> None:
    n_bins = 11
    scores = np.tile(np.arange(n_bins, dtype=np.float64)[:, None], (1, 1))
    minima = np.zeros((n_bins, 1), dtype=bool)
    minima[1, 0] = True
    minima[3, 0] = True
    orientation = np.zeros_like(scores)
    orientation[1, 0] = 0.04
    orientation[3, 0] = -0.3

    neutral = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=4,
    )
    assert neutral[1] == neutral[3]

    strong = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=4,
        orientation_threshold=0.0,
    )
    assert strong[1] != strong[3]


def test_cluster_boundary_candidates_radius_zero_and_small_inputs() -> None:
    n_bins = 10
    scores = np.tile(np.arange(n_bins, dtype=np.float64)[:, None], (1, 1))
    minima = np.zeros((n_bins, 1), dtype=bool)
    minima[2, 0] = True
    minima[4, 0] = True
    orientation = np.zeros_like(scores)

    mapping = cluster_boundary_candidates(
        scores,
        minima,
        orientation,
        minima_rank_radius=2,
        radius=0,
    )
    assert set(mapping) == {0, 2, 4, n_bins - 1}
    assert len(set(mapping.values())) == 4

    assert cluster_boundary_candidates(
        np.zeros((2, 2)),
        np.zeros((2, 2), dtype=bool),
        np.zeros((2, 2)),
        minima_rank_radius=1,
        radius=3,
    ) == {0: 0, 1: 1}
    assert cluster_boundary_candidates(
        np.zeros((1, 1)),
        np.zeros((1, 1), dtype=bool),
        np.zeros((1, 1)),
        minima_rank_radius=1,
        radius=3,
    ) == {0: 0}
    assert (
        cluster_boundary_candidates(
            np.zeros((0, 1)),
            np.zeros((0, 1), dtype=bool),
            np.zeros((0, 1)),
            minima_rank_radius=1,
            radius=3,
        )
        == {}
    )


def test_cluster_boundary_candidates_validates_inputs() -> None:
    scores = np.zeros((5, 1))
    minima = np.zeros((5, 1), dtype=bool)
    orientation = np.zeros((5, 1))
    with pytest.raises(ValueError, match="2D"):
        cluster_boundary_candidates(
            np.zeros(5), minima, orientation, minima_rank_radius=1, radius=1
        )
    with pytest.raises(ValueError, match="same shape"):
        cluster_boundary_candidates(
            scores,
            np.zeros((4, 1), dtype=bool),
            orientation,
            minima_rank_radius=1,
            radius=1,
        )
    with pytest.raises(ValueError, match="length n_bins"):
        cluster_boundary_candidates(
            scores,
            minima,
            orientation,
            minima_rank_radius=1,
            radius=1,
            informative=np.ones(4, dtype=bool),
        )
    with pytest.raises(ValueError, match="boolean"):
        cluster_boundary_candidates(
            scores,
            minima,
            orientation,
            minima_rank_radius=1,
            radius=1,
            informative=np.ones(5, dtype=np.int64),
        )
    with pytest.raises(ValueError, match="orientation_threshold"):
        cluster_boundary_candidates(
            scores,
            minima,
            orientation,
            minima_rank_radius=1,
            radius=1,
            orientation_threshold=-0.1,
        )


def test_small_chromosome_cases() -> None:
    band_one = band_from_dense(np.ones((1, 1)), band_width=2)
    scores_one = compute_boundary_scores(band_one, max_size=2)
    assert scores_one.shape == (1, 2)
    assert scale_boundaries(np.zeros((1, 2), dtype=bool), 0, 1) == [0]
    assert pairs_for_scale([0], n_bins=1) == set()

    scores_two = np.zeros((2, 2))
    assert not np.any(find_scale_minima(scores_two, minima_rank_radius=1, minima_prominence=1.96))
