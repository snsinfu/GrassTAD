from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BandedMatrix:
    """Upper-triangular band of a symmetric contact matrix.

    Column `d` of `values` stores entry `(i, i + d)` for each bin `i`.
    Entries with `i + d >= n_bins` are ignored.
    """

    values: np.ndarray
    n_bins: int
    band_width: int

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError("values must be a 2D array")
        if self.values.shape != (self.n_bins, self.band_width + 1):
            raise ValueError(
                f"values must have shape (n_bins, band_width + 1), got {self.values.shape}"
            )

    @classmethod
    def zeros(cls, n_bins: int, band_width: int) -> BandedMatrix:
        return cls(
            values=np.zeros((n_bins, band_width + 1), dtype=np.float64),
            n_bins=n_bins,
            band_width=band_width,
        )

    def get(self, row: int, col: int) -> float:
        if not (0 <= row < self.n_bins and 0 <= col < self.n_bins):
            return 0.0
        if row > col:
            row, col = col, row
        distance = col - row
        if distance > self.band_width:
            return 0.0
        return float(self.values[row, distance])


@dataclass(frozen=True)
class BandedPrefix:
    """Prefix sums of the upper triangle of a `BandedMatrix`."""

    prefix: np.ndarray
    diagonal_prefix: np.ndarray
    n_bins: int
    band_width: int

    @classmethod
    def from_banded(cls, matrix: BandedMatrix) -> BandedPrefix:
        n_bins = matrix.n_bins
        band_width = matrix.band_width
        prefix = np.zeros((n_bins, band_width + 1), dtype=np.float64)
        previous = np.zeros(band_width + 1, dtype=np.float64)

        for row in range(n_bins):
            max_distance = min(band_width, n_bins - 1 - row)
            row_values = np.zeros(band_width + 1, dtype=np.float64)
            row_values[: max_distance + 1] = matrix.values[row, : max_distance + 1]
            upper = np.empty(band_width + 1, dtype=np.float64)
            upper[:-1] = previous[1:]
            upper[-1] = previous[-1]
            increment = row_values + upper - previous
            increment[0] += previous[0]
            current = np.cumsum(increment)
            prefix[row] = current
            previous = current

        diagonal_prefix = np.zeros(n_bins + 1, dtype=np.float64)
        for row in range(n_bins):
            diagonal_prefix[row + 1] = diagonal_prefix[row] + matrix.values[row, 0]

        return cls(
            prefix=prefix,
            diagonal_prefix=diagonal_prefix,
            n_bins=n_bins,
            band_width=band_width,
        )

    def prefix_value(self, row: int, col: int) -> float:
        """Return the sum over upper-triangular cells with r <= row and c <= col."""
        if row < 0 or col < 0:
            return 0.0
        if row >= self.n_bins:
            row = self.n_bins - 1
        if col >= self.n_bins:
            col = self.n_bins - 1
        if row > col:
            return float(self.prefix[col, 0])
        distance = min(col - row, self.band_width)
        return float(self.prefix[row, distance])

    def upper_rectangle_sum(self, row0: int, row1: int, col0: int, col1: int) -> float:
        if row0 > row1 or col0 > col1:
            return 0.0
        return float(
            self.prefix_value(row1, col1)
            - self.prefix_value(row0 - 1, col1)
            - self.prefix_value(row1, col0 - 1)
            + self.prefix_value(row0 - 1, col0 - 1)
        )

    def diagonal_sum(self, start: int, end: int) -> float:
        if start > end:
            return 0.0
        return float(self.diagonal_prefix[end + 1] - self.diagonal_prefix[start])

    def diagonal_block_sum(self, start: int, end: int) -> float:
        upper = self.upper_rectangle_sum(start, end, start, end)
        diagonal = self.diagonal_sum(start, end)
        return 2.0 * upper - diagonal

    def flank_stats(self, start: int, end: int, side: str) -> tuple[float, int]:
        """Return the sum and cell count of the left or right flanking block."""
        length = end - start + 1
        if side == "left":
            row0 = max(0, start - length)
            row1 = start - 1
            col0 = start
            col1 = end
        elif side == "right":
            row0 = start
            row1 = end
            col0 = end + 1
            col1 = min(self.n_bins - 1, end + length)
        else:
            raise ValueError(f"unknown flank side: {side}")

        if row0 > row1 or col0 > col1:
            return 0.0, 0
        total = self.upper_rectangle_sum(row0, row1, col0, col1)
        count = (row1 - row0 + 1) * (col1 - col0 + 1)
        return total, count


def _validate_informative(informative: np.ndarray, n_bins: int) -> np.ndarray:
    mask = np.asarray(informative)
    if mask.ndim != 1 or mask.shape[0] != n_bins:
        raise ValueError("informative must be a 1D array with length n_bins")
    if mask.dtype != np.bool_:
        raise ValueError("informative must be a boolean array")
    return mask


def _masked_band(matrix: BandedMatrix, mask: np.ndarray) -> BandedMatrix:
    values = np.array(matrix.values, dtype=np.float64, copy=True)
    for distance in range(matrix.band_width + 1):
        valid_rows = matrix.n_bins - distance
        if valid_rows <= 0:
            break
        valid = mask[:valid_rows] & mask[distance : matrix.n_bins]
        values[:valid_rows, distance][~valid] = 0.0
    return BandedMatrix(
        values=values,
        n_bins=matrix.n_bins,
        band_width=matrix.band_width,
    )


def _validity_band(matrix: BandedMatrix, mask: np.ndarray) -> BandedMatrix:
    values = np.zeros_like(matrix.values, dtype=np.float64)
    for distance in range(matrix.band_width + 1):
        valid_rows = matrix.n_bins - distance
        if valid_rows <= 0:
            break
        valid = mask[:valid_rows] & mask[distance : matrix.n_bins]
        values[:valid_rows, distance] = valid.astype(np.float64)
    return BandedMatrix(
        values=values,
        n_bins=matrix.n_bins,
        band_width=matrix.band_width,
    )


def masked_prefixes(
    matrix: BandedMatrix,
    informative: np.ndarray,
) -> tuple[BandedPrefix, BandedPrefix]:
    """Build prefixes for a masked band and its valid-cell indicator.

    A band cell is valid when both endpoint bins are informative. The first
    prefix sums masked values, with invalid cells set to zero. The second
    prefix sums 1 for valid cells and 0 for invalid cells.
    """
    mask = _validate_informative(informative, matrix.n_bins)
    masked = _masked_band(matrix, mask)
    value_prefix = BandedPrefix.from_banded(masked)
    del masked
    weights = _validity_band(matrix, mask)
    weight_prefix = BandedPrefix.from_banded(weights)
    return value_prefix, weight_prefix


@dataclass(frozen=True)
class MaskedBandedScore:
    """Banded score with a binary valid-cell mask and matching prefixes."""

    values: BandedMatrix
    prefix: BandedPrefix
    weights: BandedMatrix
    weight_prefix: BandedPrefix

    @classmethod
    def from_mask(cls, score: BandedMatrix, informative: np.ndarray) -> MaskedBandedScore:
        """Build a masked score from a band and informative-bin mask.

        A band cell `(i, j)` is valid only when both endpoint bins are
        informative. Invalid cells contribute zero to score sums and counts.
        """
        mask = _validate_informative(informative, score.n_bins)
        values = _masked_band(score, mask)
        weights = _validity_band(score, mask)
        return cls(
            values=values,
            prefix=BandedPrefix.from_banded(values),
            weights=weights,
            weight_prefix=BandedPrefix.from_banded(weights),
        )

    def block_stats(self, start: int, end: int) -> tuple[float, float]:
        """Return score sum and valid-cell count for a symmetric block."""
        return (
            self.prefix.diagonal_block_sum(start, end),
            self.weight_prefix.diagonal_block_sum(start, end),
        )

    def flank_stats(self, start: int, end: int, side: str) -> tuple[float, float]:
        """Return score sum and valid-cell count for one flanking block."""
        total, _ = self.prefix.flank_stats(start, end, side)
        weight_total, _ = self.weight_prefix.flank_stats(start, end, side)
        return total, weight_total

    def diagonal_cell(self, bin_index: int) -> tuple[float, float]:
        """Return score and validity of the diagonal cell at `bin_index`."""
        if not 0 <= bin_index < self.values.n_bins:
            return 0.0, 0.0
        return (
            float(self.values.values[bin_index, 0]),
            float(self.weights.values[bin_index, 0]),
        )
