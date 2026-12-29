from __future__ import annotations

import numpy as np
import pytest

from grasstad.matrix import BandedMatrix, MaskedBandedScore
from grasstad.overlap import call_overlap


def make_score(dense: np.ndarray) -> MaskedBandedScore:
    n_bins = dense.shape[0]
    band_width = n_bins - 1
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(n_bins):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    band = BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)
    return MaskedBandedScore.from_mask(band, np.ones(n_bins, dtype=bool))


def test_overlap_mode_keeps_partial_overlaps_across_scales() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:6, 0:6] = 1.0
    dense[3:10, 3:10] = 1.0

    domains = call_overlap(
        make_score(dense),
        [{(0, 5)}, {(3, 9)}],
        penalty=0.1,
    )

    assert [(domain.start_bin, domain.end_bin) for domain in domains] == [
        (0, 5),
        (3, 9),
    ]
    assert all(domain.score > 0.0 for domain in domains)
    assert all(domain.mean == pytest.approx(1.0) for domain in domains)


def test_overlap_mode_deduplicates_identical_intervals() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:6, 0:6] = 1.0

    domains = call_overlap(
        make_score(dense),
        [{(0, 5)}, {(0, 5)}],
        penalty=0.1,
    )

    assert len(domains) == 1
    assert (domains[0].start_bin, domains[0].end_bin) == (0, 5)
    assert domains[0].mean == pytest.approx(1.0)
    assert domains[0].score == pytest.approx(0.9)


def test_overlap_mode_segmentation_allows_shared_boundary_and_gaps() -> None:
    n_bins = 12
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:3, 0:3] = 1.0
    dense[2:6, 2:6] = 1.0
    dense[6:9, 6:9] = 1.0

    domains = call_overlap(
        make_score(dense),
        [{(0, 2), (2, 5), (6, 8)}],
        penalty=0.1,
    )

    assert [(domain.start_bin, domain.end_bin) for domain in domains] == [
        (0, 2),
        (2, 5),
        (6, 8),
    ]
    assert all(domain.score > 0.0 for domain in domains)


def test_overlap_mode_rejects_nonpositive_intervals() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[2:6, 2:6] = 0.05

    assert call_overlap(make_score(dense), [{(2, 5)}], penalty=0.1) == []


def test_overlap_masks_uninformative_bins_from_block_mean() -> None:
    n_bins = 8
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    dense[0:7, 0:7] = 1.0
    dense[3, :] = 0.0
    dense[:, 3] = 0.0
    informative = np.ones(n_bins, dtype=bool)
    informative[3] = False
    n_bins = dense.shape[0]
    band_width = n_bins - 1
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(n_bins):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    score = MaskedBandedScore.from_mask(
        BandedMatrix(values=values, n_bins=n_bins, band_width=band_width),
        informative,
    )

    domains = call_overlap(score, [{(0, 6)}], penalty=0.8)

    assert [(domain.start_bin, domain.end_bin) for domain in domains] == [(0, 6)]
    assert domains[0].mean == pytest.approx(1.0)


def test_overlap_fully_masked_interval_is_rejected() -> None:
    n_bins = 8
    dense = np.ones((n_bins, n_bins), dtype=np.float64)
    informative = np.ones(n_bins, dtype=bool)
    informative[3:6] = False
    n_bins = dense.shape[0]
    band_width = n_bins - 1
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(n_bins):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    score = MaskedBandedScore.from_mask(
        BandedMatrix(values=values, n_bins=n_bins, band_width=band_width),
        informative,
    )

    assert call_overlap(score, [{(3, 5)}], penalty=0.1) == []
