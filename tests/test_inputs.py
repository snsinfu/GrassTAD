from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from grasstad.inputs import load_cooler
from tests.helpers import make_symmetric_counts, write_cooler


def test_load_cooler_raw_bands_and_metadata(tmp_path: Path) -> None:
    counts_chr1 = make_symmetric_counts(5, seed=1)
    counts_chr2 = make_symmetric_counts(3, seed=2)
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": counts_chr1, "chr2": counts_chr2})

    result = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )

    assert result.resolution == 10
    assert result.balanced is False
    assert result.weight_name is None
    assert [chrom.info.name for chrom in result.chromosomes] == ["chr1", "chr2"]

    chr1 = result.chromosomes[0]
    assert chr1.info.n_bins == 5
    assert chr1.info.bin_offset == 0
    assert chr1.info.length == 50
    assert chr1.counts.values.shape == (5, 3)
    for row in range(5):
        for distance in range(3):
            if row + distance < 5:
                assert chr1.counts.values[row, distance] == counts_chr1[row, row + distance]
    assert chr1.counts.get(0, 4) == 0.0

    chr2 = result.chromosomes[1]
    assert chr2.info.bin_offset == 5
    assert chr2.info.length == 30
    assert chr2.counts.values.shape == (3, 3)


def test_load_cooler_balances_and_raw_mode(tmp_path: Path) -> None:
    counts_chr1 = make_symmetric_counts(4, seed=3)
    weights_chr1 = np.array([1.0, 2.0, 0.5, 1.0])
    path = tmp_path / "weighted.cool"
    write_cooler(path, {"chr1": counts_chr1}, weights={"chr1": weights_chr1})

    balanced = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=False,
        band_width=3,
    )
    assert balanced.balanced is True
    assert balanced.weight_name == "weight"
    band = balanced.chromosomes[0].counts
    for row in range(4):
        for col in range(row, 4):
            expected = counts_chr1[row, col] * weights_chr1[row] * weights_chr1[col]
            assert band.get(row, col) == pytest.approx(expected)

    raw = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=3,
    )
    assert raw.balanced is False
    assert raw.weight_name is None
    assert raw.chromosomes[0].counts.values[0, 0] == counts_chr1[0, 0]


def test_load_cooler_without_weights_warns_and_falls_back(tmp_path: Path) -> None:
    path = tmp_path / "unweighted.cool"
    write_cooler(path, {"chr1": make_symmetric_counts(3, seed=4)})

    with pytest.warns(UserWarning, match="no balancing weights"):
        result = load_cooler(
            path,
            resolution=None,
            chromosomes=None,
            no_balance=False,
            band_width=2,
        )

    assert result.balanced is False
    assert result.weight_name is None


def test_load_cooler_selects_chromosomes_in_cooler_order(tmp_path: Path) -> None:
    path = tmp_path / "chroms.cool"
    write_cooler(
        path,
        {
            "chr1": make_symmetric_counts(3, seed=5),
            "chr2": make_symmetric_counts(2, seed=6),
            "chr3": make_symmetric_counts(4, seed=7),
        },
    )

    result = load_cooler(
        path,
        resolution=None,
        chromosomes=["chr3", "chr1"],
        no_balance=True,
        band_width=2,
    )
    assert [chrom.info.name for chrom in result.chromosomes] == ["chr1", "chr3"]

    with pytest.raises(ValueError, match="unknown chromosome"):
        load_cooler(
            path,
            resolution=None,
            chromosomes=["chrX"],
            no_balance=True,
            band_width=2,
        )

    with pytest.raises(ValueError, match="at least one chromosome"):
        load_cooler(
            path,
            resolution=None,
            chromosomes=[" "],
            no_balance=True,
            band_width=2,
        )


def test_load_multiresolution_cooler(tmp_path: Path) -> None:
    path = tmp_path / "multi.mcool"
    write_cooler(
        path,
        {"chr1": make_symmetric_counts(8, seed=8)},
        resolution=10,
        mode="a",
    )
    write_cooler(
        path,
        {"chr1": make_symmetric_counts(4, seed=9)},
        resolution=20,
        mode="a",
    )

    selected = load_cooler(
        path,
        resolution=10,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )
    assert selected.resolution == 10
    assert selected.chromosomes[0].info.n_bins == 8

    with pytest.raises(ValueError, match="multiple resolutions"):
        load_cooler(
            path,
            resolution=None,
            chromosomes=None,
            no_balance=True,
            band_width=2,
        )

    with pytest.raises(ValueError, match="available resolutions: 10, 20"):
        load_cooler(
            path,
            resolution=15,
            chromosomes=None,
            no_balance=True,
            band_width=2,
        )


def test_load_cooler_rejects_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cooler(
            tmp_path / "missing.cool",
            resolution=None,
            chromosomes=None,
            no_balance=True,
            band_width=2,
        )

    not_cooler = tmp_path / "not_cooler.cool"
    not_cooler.write_text("not hdf5")
    with pytest.raises(ValueError, match="not a cooler file"):
        load_cooler(
            not_cooler,
            resolution=None,
            chromosomes=None,
            no_balance=True,
            band_width=2,
        )


def test_load_single_resolution_mcool_without_resolution_flag(tmp_path: Path) -> None:
    path = tmp_path / "single.mcool"
    write_cooler(
        path,
        {"chr1": make_symmetric_counts(4, seed=10)},
        resolution=10,
        mode="a",
    )

    result = load_cooler(
        path,
        resolution=None,
        chromosomes=None,
        no_balance=True,
        band_width=2,
    )
    assert result.resolution == 10
    assert result.chromosomes[0].info.n_bins == 4
