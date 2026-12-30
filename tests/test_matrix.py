from __future__ import annotations

import numpy as np
import pytest

from grasstad.matrix import BandedMatrix, BandedPrefix, MaskedBandedScore, masked_prefixes


def make_symmetric_dense(n_bins: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dense = np.zeros((n_bins, n_bins), dtype=np.float64)
    for row in range(n_bins):
        for col in range(row, n_bins):
            value = rng.normal()
            dense[row, col] = value
            dense[col, row] = value
    return dense


def make_banded(dense: np.ndarray, band_width: int) -> BandedMatrix:
    n_bins = dense.shape[0]
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    for distance in range(min(band_width + 1, n_bins)):
        rows = np.arange(n_bins - distance)
        values[rows, distance] = dense[rows, rows + distance]
    return BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)


def test_banded_matrix_get_is_symmetric() -> None:
    dense = make_symmetric_dense(8)
    matrix = make_banded(dense, band_width=4)

    assert matrix.get(1, 3) == dense[1, 3]
    assert matrix.get(3, 1) == dense[3, 1]
    assert matrix.get(0, 6) == 0.0
    assert matrix.get(-1, 2) == 0.0
    assert matrix.get(2, 9) == 0.0


def test_prefix_rectangle_sum_matches_dense() -> None:
    dense = make_symmetric_dense(12)
    prefix = BandedPrefix.from_banded(make_banded(dense, band_width=11))

    for row0 in range(0, 10, 3):
        for row1 in range(row0, 12, 4):
            for col0 in range(0, 10, 3):
                for col1 in range(col0, 12, 4):
                    expected = 0.0
                    for row in range(row0, row1 + 1):
                        for col in range(col0, col1 + 1):
                            if col >= row:
                                expected += dense[row, col]
                    got = prefix.upper_rectangle_sum(row0, row1, col0, col1)
                    assert got == pytest.approx(expected)


def test_diagonal_block_sum_matches_dense() -> None:
    dense = make_symmetric_dense(12)
    prefix = BandedPrefix.from_banded(make_banded(dense, band_width=11))

    for start, end in [(0, 0), (2, 5), (4, 11), (7, 9)]:
        expected = dense[start : end + 1, start : end + 1].sum()
        assert prefix.diagonal_block_sum(start, end) == pytest.approx(expected)
        assert prefix.diagonal_sum(start, end) == pytest.approx(
            np.trace(dense[start : end + 1, start : end + 1])
        )


def test_flank_stats_match_dense() -> None:
    dense = make_symmetric_dense(12)
    prefix = BandedPrefix.from_banded(make_banded(dense, band_width=11))

    for start, end in [(0, 3), (2, 6), (5, 11), (8, 11)]:
        length = end - start + 1

        left_row0 = max(0, start - length)
        left_row1 = start - 1
        if left_row0 <= left_row1:
            expected_left = dense[left_row0 : left_row1 + 1, start : end + 1].sum()
            expected_left_count = (left_row1 - left_row0 + 1) * length
        else:
            expected_left = 0.0
            expected_left_count = 0
        total, count = prefix.flank_stats(start, end, "left")
        assert total == pytest.approx(expected_left)
        assert count == expected_left_count

        right_col0 = end + 1
        right_col1 = min(11, end + length)
        if right_col0 <= right_col1:
            expected_right = dense[start : end + 1, right_col0 : right_col1 + 1].sum()
            expected_right_count = length * (right_col1 - right_col0 + 1)
        else:
            expected_right = 0.0
            expected_right_count = 0
        total, count = prefix.flank_stats(start, end, "right")
        assert total == pytest.approx(expected_right)
        assert count == expected_right_count


def test_truncated_band_ignores_outside_band() -> None:
    dense = np.zeros((10, 10), dtype=np.float64)
    rng = np.random.default_rng(3)
    for row in range(10):
        for distance in range(0, 5):
            col = row + distance
            if col < 10:
                value = rng.normal()
                dense[row, col] = value
                dense[col, row] = value
    prefix = BandedPrefix.from_banded(make_banded(dense, band_width=4))

    assert prefix.upper_rectangle_sum(1, 4, 2, 6) == pytest.approx(
        sum(dense[row, col] for row in range(1, 5) for col in range(2, 7) if col >= row)
    )
    assert prefix.diagonal_block_sum(0, 4) == pytest.approx(dense[:5, :5].sum())


def test_masked_prefixes_exclude_invalid_bins() -> None:
    dense = make_symmetric_dense(6, seed=6)
    informative = np.array([True, False, True, True, False, True], dtype=bool)
    band = make_banded(dense, band_width=5)

    value_prefix, weight_prefix = masked_prefixes(band, informative)

    row0, row1, col0, col1 = 1, 3, 3, 5
    valid_rows = informative[row0 : row1 + 1]
    valid_cols = informative[col0 : col1 + 1]
    expected_values = 0.0
    expected_weights = 0.0
    for row in range(row0, row1 + 1):
        for col in range(col0, col1 + 1):
            if not (informative[row] and informative[col]):
                continue
            expected_weights += 1.0
            if col >= row:
                expected_values += dense[row, col]

    assert value_prefix.upper_rectangle_sum(row0, row1, col0, col1) == pytest.approx(
        expected_values
    )
    assert weight_prefix.upper_rectangle_sum(row0, row1, col0, col1) == pytest.approx(
        expected_weights
    )


def test_masked_prefixes_reject_invalid_mask() -> None:
    band = make_banded(make_symmetric_dense(3), band_width=2)

    with pytest.raises(ValueError, match="informative"):
        masked_prefixes(band, np.array([True, False]))
    with pytest.raises(ValueError, match="boolean"):
        masked_prefixes(band, np.array([1, 0, 1]))


def test_masked_score_block_stats_exclude_invalid_bins() -> None:
    dense = make_symmetric_dense(6, seed=4)
    score = MaskedBandedScore.from_mask(
        make_banded(dense, band_width=5),
        np.array([True, False, True, True, False, True], dtype=bool),
    )

    informative = np.array([True, False, True, True, False, True], dtype=bool)
    for start, end in [(0, 2), (1, 4), (2, 5)]:
        valid = informative[start : end + 1]
        expected = dense[start : end + 1, start : end + 1][np.ix_(valid, valid)].sum()
        total, count = score.block_stats(start, end)
        assert total == pytest.approx(expected)
        assert count == pytest.approx(valid.sum() ** 2)


def test_masked_score_flank_stats_and_diagonal_cell() -> None:
    dense = make_symmetric_dense(7, seed=5)
    informative = np.array([True, True, False, True, True, True, True], dtype=bool)
    score = MaskedBandedScore.from_mask(
        make_banded(dense, band_width=6),
        informative,
    )

    start, end = 3, 5
    length = end - start + 1
    row0 = max(0, start - length)
    row1 = start - 1
    valid_rows = informative[row0 : row1 + 1]
    valid_cols = informative[start : end + 1]
    expected = dense[row0 : row1 + 1, start : end + 1][
        np.ix_(valid_rows, valid_cols)
    ].sum()
    total, count = score.flank_stats(start, end, "left")
    assert total == pytest.approx(expected)
    assert count == pytest.approx(valid_rows.sum() * valid_cols.sum())

    value, weight = score.diagonal_cell(4)
    assert value == pytest.approx(dense[4, 4])
    assert weight == 1.0
    value, weight = score.diagonal_cell(2)
    assert value == 0.0
    assert weight == 0.0


def test_masked_score_rejects_invalid_mask() -> None:
    dense = make_symmetric_dense(3)
    score = make_banded(dense, band_width=2)

    with pytest.raises(ValueError, match="informative"):
        MaskedBandedScore.from_mask(score, np.array([True, False]))
    with pytest.raises(ValueError, match="boolean"):
        MaskedBandedScore.from_mask(score, np.array([1, 0, 1]))
