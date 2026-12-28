from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grasstad.inputs import load_cooler
from grasstad.matrix import BandedMatrix
from grasstad.normalize import (
    compute_default_pseudocount,
    fill_missing_diagonal_mean,
    find_uninformative_bins,
    log_oe_from_expected,
    normalize_contact_input,
)
from tests.helpers import make_symmetric_counts, write_cooler


def test_default_pseudocount_matches_low_positive_quantile(tmp_path: Path) -> None:
    counts_chr1 = np.full((20, 20), 5, dtype=np.int64)
    counts_chr1[0, 0] = 1
    counts_chr2 = np.full((10, 10), 7, dtype=np.int64)
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": counts_chr1, "chr2": counts_chr2})
    contact = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=3,
    )

    positive_values = np.concatenate(
        [
            chromosome.counts.values[chromosome.counts.values > 0]
            for chromosome in contact.chromosomes
        ]
    )
    expected_pseudocount = float(np.quantile(positive_values, 0.001))
    assert expected_pseudocount > 1.0
    assert compute_default_pseudocount(contact) == pytest.approx(expected_pseudocount)

    pseudocount = normalize_contact_input(contact)
    assert pseudocount == pytest.approx(expected_pseudocount)

    for chromosome in contact.chromosomes:
        assert chromosome.expected is not None
        assert chromosome.log_oe is not None
        assert chromosome.log_oe.values.shape == chromosome.counts.values.shape
        for row in range(chromosome.info.n_bins):
            for distance in range(chromosome.counts.band_width + 1):
                col = row + distance
                if col >= chromosome.info.n_bins:
                    continue
                expected = chromosome.expected[distance]
                observed = chromosome.counts.values[row, distance]
                if np.isfinite(expected) and expected > 0:
                    value = chromosome.log_oe.values[row, distance]
                    assert value == pytest.approx(
                        np.log2((observed + pseudocount) / (expected + pseudocount))
                    )
                else:
                    assert chromosome.log_oe.values[row, distance] == 0.0


def test_pseudocount_override_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_symmetric_counts(4, seed=13)})
    contact = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )

    assert normalize_contact_input(contact, pseudocount=0.5) == 0.5
    chromosome = contact.chromosomes[0]
    assert chromosome.expected is not None
    assert chromosome.log_oe is not None
    for distance in range(chromosome.expected.size):
        expected = chromosome.expected[distance]
        if np.isfinite(expected) and expected > 0:
            assert chromosome.log_oe.values[0, distance] == pytest.approx(
                np.log2((chromosome.counts.values[0, distance] + 0.5) / (expected + 0.5))
            )

    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="pseudocount"):
            normalize_contact_input(contact, pseudocount=invalid)


def test_find_uninformative_bins_detects_zero_and_nan_bins() -> None:
    values = np.array(
        [
            [1.0, 0.0, 0.0, 2.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=4, band_width=4)

    uninformative = find_uninformative_bins(counts)

    # Bin 0 has a diagonal entry, bin 3 shares (0, 3), and bin 3's NaN
    # diagonal does not cancel that. Bins 1 and 2 have only zero or non-finite
    # entries once padding beyond n_bins is ignored.
    assert uninformative.tolist() == [False, True, True, False]


def test_find_uninformative_bins_ignores_band_padding() -> None:
    values = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 7.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=2)

    uninformative = find_uninformative_bins(counts)

    # The value 7 at row 2, distance 2 is padding (2 + 2 >= 3) and must not
    # mark any bin informative.
    assert uninformative.tolist() == [False, False, True]


def test_find_uninformative_bins_uses_column_entries() -> None:
    values = np.array(
        [
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=3)

    uninformative = find_uninformative_bins(counts)

    # (0, 1) marks both bin 0 and bin 1 informative through the column side of
    # bin 1; bin 2 has no finite nonzero entry.
    assert uninformative.tolist() == [False, False, True]


def test_find_uninformative_bins_handles_single_bin() -> None:
    counts = BandedMatrix(
        values=np.array([[0.0, 1.0]], dtype=np.float64),
        n_bins=1,
        band_width=1,
    )

    uninformative = find_uninformative_bins(counts)

    assert uninformative.tolist() == [True]
    assert uninformative.dtype == np.bool_


def test_fill_missing_diagonal_mean_uses_valid_diagonal_values() -> None:
    values = np.array(
        [
            [np.nan, 2.0, np.nan, 1.0],
            [4.0, 2.0, 7.0, 5.0],
            [6.0, np.nan, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=3, band_width=3)

    filled = fill_missing_diagonal_mean(counts)

    assert filled.n_bins == counts.n_bins
    assert filled.band_width == counts.band_width
    assert filled.values[0, 0] == pytest.approx(5.0)
    assert filled.values[0, 1] == pytest.approx(2.0)
    assert filled.values[0, 2] == 0.0
    assert filled.values[1, 0] == pytest.approx(4.0)
    assert filled.values[1, 1] == pytest.approx(2.0)
    assert filled.values[2, 0] == pytest.approx(6.0)
    assert np.isnan(counts.values[0, 0])


def test_log_oe_from_expected_handles_missing_and_invalid_values() -> None:
    values = np.array(
        [
            [2.0, np.nan, 3.0, 4.0],
            [1.0, 2.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    counts = BandedMatrix(values=values, n_bins=2, band_width=3)
    expected = np.array([2.0, 0.0, np.nan, 4.0], dtype=np.float64)

    log_oe = log_oe_from_expected(counts, expected, pseudocount=1.0)

    assert log_oe.values[0, 0] == pytest.approx(np.log2((2.0 + 1.0) / (2.0 + 1.0)))
    assert log_oe.values[0, 1] == 0.0
    assert log_oe.values[0, 2] == 0.0
    assert log_oe.values[0, 3] == pytest.approx(np.log2((4.0 + 1.0) / (4.0 + 1.0)))
    assert log_oe.values[1, 0] == pytest.approx(np.log2((1.0 + 1.0) / (2.0 + 1.0)))

    with pytest.raises(ValueError, match="expected vector length"):
        log_oe_from_expected(counts, np.array([1.0]), pseudocount=1.0)

    negative = BandedMatrix(
        values=np.array([[-1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        n_bins=2,
        band_width=1,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        log_oe_from_expected(negative, np.ones(2), pseudocount=1.0)


def test_normalization_uses_balancing_weights(tmp_path: Path) -> None:
    counts = make_symmetric_counts(5, seed=14)
    weights = np.array([1.0, 0.5, 2.0, 1.0, 1.5])
    path = tmp_path / "weighted.cool"
    write_cooler(path, {"chr1": counts}, weights={"chr1": weights})

    balanced = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=False,
        band_width=2,
    )
    raw = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )
    normalize_contact_input(balanced)
    normalize_contact_input(raw)

    balanced_expected = balanced.chromosomes[0].expected
    raw_expected = raw.chromosomes[0].expected
    assert balanced_expected is not None
    assert raw_expected is not None
    assert balanced_expected[1] != pytest.approx(raw_expected[1])
    assert np.isfinite(balanced_expected[0])
    assert np.isfinite(raw_expected[0])


def test_normalization_warns_on_invalid_expected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_symmetric_counts(4, seed=15)})
    contact = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )

    def fake_expected_cis(*args: object, **kwargs: object) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "region1": ["chr1", "chr1", "chr1"],
                "region2": ["chr1", "chr1", "chr1"],
                "dist": [0, 1, 2],
                "count.avg": [0.0, 0.0, 0.0],
                "count.avg.smoothed": [np.nan, np.nan, np.nan],
            }
        )

    monkeypatch.setattr("grasstad.normalize.expected_cis", fake_expected_cis)

    with pytest.warns(UserWarning, match="expected P\\(s\\)"):
        normalize_contact_input(contact)

    chromosome = contact.chromosomes[0]
    assert chromosome.log_oe is not None
    assert np.all(chromosome.log_oe.values == 0.0)
