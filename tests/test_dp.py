from __future__ import annotations

import numpy as np
import pytest

from grasstad.dp import call_forest, call_partition
from grasstad.matrix import BandedMatrix, MaskedBandedScore
from grasstad.types import TadNode


def band_from_dense(dense: np.ndarray) -> BandedMatrix:
    n_bins = dense.shape[0]
    band_width = n_bins - 1
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(n_bins):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    return BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)


def make_score(dense: np.ndarray) -> MaskedBandedScore:
    band = band_from_dense(dense)
    return MaskedBandedScore.from_mask(band, np.ones(dense.shape[0], dtype=bool))


def node_signature(node: TadNode) -> tuple[int, int]:
    return node.start_bin, node.end_bin


def test_strong_nested_parent_keeps_children_and_exclusive_mean() -> None:
    n_bins = 10
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start, end in ((0, 4), (4, 9)):
        dense[start : end + 1, start : end + 1] = 1.0
    dense[:4, 5:] = 0.8
    dense[5:, :4] = 0.8

    score = make_score(dense)
    roots = call_forest(
        score,
        {(0, 4), (4, 9), (0, 9)},
        penalty=0.1,
        max_size=10,
    )

    assert len(roots) == 1
    parent = roots[0]
    assert node_signature(parent) == (0, 9)
    assert parent.mean == pytest.approx(0.8)
    assert parent.score == pytest.approx(0.7)
    assert [node_signature(child) for child in parent.children] == [(0, 4), (4, 9)]
    for child in parent.children:
        assert child.mean == pytest.approx(1.0)
        assert child.score > 0.0
        assert child.children == []


def test_weak_parent_is_rejected_and_children_become_roots() -> None:
    n_bins = 10
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start, end in ((0, 4), (4, 9)):
        dense[start : end + 1, start : end + 1] = 1.0

    score = make_score(dense)
    roots = call_forest(
        score,
        {(0, 4), (4, 9), (0, 9)},
        penalty=0.1,
        max_size=10,
    )

    assert [node_signature(root) for root in roots] == [(0, 4), (4, 9)]
    for root in roots:
        assert root.children == []
        assert root.score > 0.0


def test_flank_baseline_uses_larger_of_left_and_right() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[2:6, 2:6] = 2.0
    dense[2:6, 6:8] = 1.0
    dense[6:8, 2:6] = 1.0

    score = make_score(dense)
    roots = call_forest(
        score,
        {(2, 5)},
        penalty=0.1,
        max_size=4,
    )

    assert len(roots) == 1
    root = roots[0]
    assert node_signature(root) == (2, 5)
    assert root.mean == pytest.approx(2.0)
    assert root.score == pytest.approx(2.0 - 1.0 - 0.1)


def test_nonpositive_own_score_is_not_emitted() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[2:6, 2:6] = 0.05

    score = make_score(dense)
    roots = call_forest(
        score,
        {(2, 5)},
        penalty=0.1,
        max_size=4,
    )

    assert roots == []


def test_disjoint_roots_are_ordered_left_to_right() -> None:
    n_bins = 10
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:3, 0:3] = 1.0
    dense[5:8, 5:8] = 1.0

    score = make_score(dense)
    roots = call_forest(
        score,
        {(0, 2), (5, 7)},
        penalty=0.1,
        max_size=3,
    )

    assert [node_signature(root) for root in roots] == [(0, 2), (5, 7)]
    assert all(root.score == pytest.approx(0.9) for root in roots)


def test_masked_domain_spanning_uninformative_bins_uses_valid_cells_only() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:7, 0:7] = 1.0
    dense[3, :] = 0.0
    dense[:, 3] = 0.0
    informative = np.ones(n_bins, dtype=bool)
    informative[3] = False
    score = MaskedBandedScore.from_mask(band_from_dense(dense), informative)

    roots = call_forest(score, {(0, 6)}, penalty=0.8, max_size=8)

    assert [node_signature(root) for root in roots] == [(0, 6)]
    assert roots[0].mean == pytest.approx(1.0)


def test_fully_masked_interval_is_not_emitted() -> None:
    n_bins = 8
    dense = np.ones((n_bins, n_bins), dtype=np.float64)
    informative = np.ones(n_bins, dtype=bool)
    informative[3:6] = False
    score = MaskedBandedScore.from_mask(band_from_dense(dense), informative)

    assert call_forest(score, {(3, 5)}, penalty=0.1, max_size=8) == []


def test_partition_parent_keeps_partition_children_and_exclusive_mean() -> None:
    n_bins = 13
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start, end in ((1, 5), (5, 10)):
        dense[start : end + 1, start : end + 1] = 1.0
    dense[1:5, 6:11] = 0.8
    dense[6:11, 1:5] = 0.8

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 1), (1, 5), (5, 10), (1, 10), (10, 12)},
        penalty=0.1,
        min_size=3,
        max_size=10,
    )

    assert len(roots) == 1
    parent = roots[0]
    assert node_signature(parent) == (1, 10)
    assert parent.mean == pytest.approx(0.8)
    assert parent.score == pytest.approx(0.7)
    assert [node_signature(child) for child in parent.children] == [(1, 5), (5, 10)]
    for child in parent.children:
        assert child.mean == pytest.approx(1.0)
        assert child.score > 0.0
        assert child.children == []


def test_partition_weak_parent_is_not_emitted_and_children_become_roots() -> None:
    n_bins = 13
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start, end in ((1, 5), (5, 10)):
        dense[start : end + 1, start : end + 1] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 1), (1, 5), (5, 10), (1, 10), (10, 12)},
        penalty=0.1,
        min_size=3,
        max_size=10,
    )

    assert [node_signature(root) for root in roots] == [(1, 5), (5, 10)]
    assert all(root.children == [] for root in roots)
    assert all(root.score > 0.0 for root in roots)


def test_partition_flank_baseline_uses_larger_of_left_and_right() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[2:6, 2:6] = 2.0
    dense[2:6, 6:10] = 1.0
    dense[6:10, 2:6] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 2), (2, 5), (5, 11)},
        penalty=0.1,
        min_size=3,
        max_size=4,
    )

    assert len(roots) == 1
    root = roots[0]
    assert node_signature(root) == (2, 5)
    assert root.mean == pytest.approx(2.0)
    assert root.score == pytest.approx(2.0 - 1.0 - 0.1)


def test_partition_nonpositive_score_is_not_emitted() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[2:6, 2:6] = 0.05

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 2), (2, 5), (5, 11)},
        penalty=0.1,
        min_size=3,
        max_size=4,
    )

    assert roots == []


def test_partition_disjoint_roots_are_ordered_left_to_right() -> None:
    n_bins = 10
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:3, 0:3] = 1.0
    dense[5:8, 5:8] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 2), (2, 5), (5, 7), (7, 9)},
        penalty=0.1,
        min_size=3,
        max_size=3,
    )

    assert [node_signature(root) for root in roots] == [(0, 2), (5, 7)]
    assert all(root.score == pytest.approx(0.9) for root in roots)


def test_partition_hidden_root_never_emits_whole_chromosome() -> None:
    n_bins = 6
    dense = np.ones((n_bins, n_bins), dtype=np.float64)
    score = make_score(dense)

    assert call_partition(score, {(0, 5)}, penalty=0.1, min_size=3, max_size=6) == []


def test_partition_size_gate_rejects_short_and_allows_oversize_filler() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[4:7, 4:7] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 4), (4, 6), (6, 11)},
        penalty=0.1,
        min_size=3,
        max_size=5,
    )

    assert [node_signature(root) for root in roots] == [(4, 6)]


def test_partition_short_interval_cannot_be_emitted() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[4:6, 4:6] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 4), (4, 5), (5, 11)},
        penalty=0.1,
        min_size=3,
        max_size=5,
    )

    assert roots == []


def test_partition_recursion_prevents_near_duplicate_nesting_without_side_pairs() -> None:
    n_bins = 20
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[3:15, 3:15] = 1.0

    score = make_score(dense)
    roots = call_partition(
        score,
        {(0, 2), (2, 15), (3, 14), (15, 19)},
        penalty=0.1,
        min_size=3,
        max_size=14,
    )

    assert [node_signature(root) for root in roots] == [(2, 15)]
    assert roots[0].children == []


def test_partition_masked_domain_spanning_uninformative_bins_uses_valid_cells() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:7, 0:7] = 1.0
    dense[3, :] = 0.0
    dense[:, 3] = 0.0
    informative = np.ones(n_bins, dtype=bool)
    informative[3] = False
    score = MaskedBandedScore.from_mask(band_from_dense(dense), informative)

    roots = call_partition(
        score,
        {(0, 6), (6, 7)},
        penalty=0.8,
        min_size=1,
        max_size=8,
    )

    assert [node_signature(root) for root in roots] == [(0, 6)]
    assert roots[0].mean == pytest.approx(1.0)


def test_partition_fully_masked_interval_is_not_emitted() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[3:6, 3:6] = 1.0
    informative = np.ones(n_bins, dtype=bool)
    informative[3:6] = False
    score = MaskedBandedScore.from_mask(band_from_dense(dense), informative)

    roots = call_partition(
        score,
        {(0, 3), (3, 5), (5, 7)},
        penalty=0.1,
        min_size=3,
        max_size=8,
    )
    assert roots == []
