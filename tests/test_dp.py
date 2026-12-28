from __future__ import annotations

import numpy as np
import pytest

from grasstad.dp import call_forest
from grasstad.matrix import BandedMatrix, BandedPrefix
from grasstad.types import TadNode


def band_from_dense(dense: np.ndarray) -> BandedMatrix:
    n_bins = dense.shape[0]
    band_width = n_bins - 1
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(n_bins):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    return BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)


def make_prefix(dense: np.ndarray) -> tuple[BandedMatrix, BandedPrefix]:
    band = band_from_dense(dense)
    return band, BandedPrefix.from_banded(band)


def node_signature(node: TadNode) -> tuple[int, int]:
    return node.start_bin, node.end_bin


def test_strong_nested_parent_keeps_children_and_exclusive_mean() -> None:
    n_bins = 10
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for start, end in ((0, 4), (4, 9)):
        dense[start : end + 1, start : end + 1] = 1.0
    dense[:4, 5:] = 0.8
    dense[5:, :4] = 0.8

    band, prefix = make_prefix(dense)
    roots = call_forest(
        band,
        prefix,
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

    band, prefix = make_prefix(dense)
    roots = call_forest(
        band,
        prefix,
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

    band, prefix = make_prefix(dense)
    roots = call_forest(
        band,
        prefix,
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

    band, prefix = make_prefix(dense)
    roots = call_forest(
        band,
        prefix,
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

    band, prefix = make_prefix(dense)
    roots = call_forest(
        band,
        prefix,
        {(0, 2), (5, 7)},
        penalty=0.1,
        max_size=3,
    )

    assert [node_signature(root) for root in roots] == [(0, 2), (5, 7)]
    assert all(root.score == pytest.approx(0.9) for root in roots)
