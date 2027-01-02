from __future__ import annotations

import numpy as np
import pytest

from grasstad.matrix import BandedMatrix, MaskedBandedScore
from grasstad.overlap import FlatDomain, call_overlap, deduplicate_domains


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


def test_deduplicate_domains_keeps_best_score_per_cluster_pair() -> None:
    domains = [
        FlatDomain(start_bin=1, end_bin=5, mean=1.0, score=0.2),
        FlatDomain(start_bin=2, end_bin=5, mean=1.1, score=0.5),
        FlatDomain(start_bin=1, end_bin=6, mean=1.0, score=0.3),
    ]
    clusters = {1: 0, 2: 0, 5: 1, 6: 2}

    deduplicated = deduplicate_domains(domains, boundary_clusters=clusters)

    assert [(domain.start_bin, domain.end_bin) for domain in deduplicated] == [
        (1, 6),
        (2, 5),
    ]
    assert deduplicated[1].score == pytest.approx(0.5)


def test_deduplicate_domains_tie_breaks_by_start_then_end() -> None:
    domains = [
        FlatDomain(start_bin=2, end_bin=5, mean=1.0, score=0.5),
        FlatDomain(start_bin=1, end_bin=5, mean=1.0, score=0.5),
    ]
    clusters = {1: 0, 2: 0, 5: 1}

    deduplicated = deduplicate_domains(domains, clusters)

    assert [(domain.start_bin, domain.end_bin) for domain in deduplicated] == [(1, 5)]


def test_deduplicate_domains_preserves_distinct_overlaps_and_missing_clusters() -> None:
    domains = [
        FlatDomain(start_bin=1, end_bin=5, mean=1.0, score=0.5),
        FlatDomain(start_bin=3, end_bin=5, mean=1.0, score=0.4),
        FlatDomain(start_bin=1, end_bin=7, mean=1.0, score=0.3),
    ]
    clusters = {1: 0, 3: 1, 5: 2, 7: 3}

    deduplicated = deduplicate_domains(domains, clusters)

    assert [(domain.start_bin, domain.end_bin) for domain in deduplicated] == [
        (1, 5),
        (1, 7),
        (3, 5),
    ]

    partially_mapped = deduplicate_domains(domains[:2], {1: 0, 3: 0, 5: 2})
    assert [(domain.start_bin, domain.end_bin) for domain in partially_mapped] == [(1, 5)]
    missing_end = deduplicate_domains(
        [
            FlatDomain(start_bin=1, end_bin=5, mean=1.0, score=0.5),
            FlatDomain(start_bin=1, end_bin=6, mean=1.0, score=0.4),
        ],
        {1: 0},
    )
    assert [(domain.start_bin, domain.end_bin) for domain in missing_end] == [(1, 5), (1, 6)]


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
