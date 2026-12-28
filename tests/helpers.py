from __future__ import annotations

from pathlib import Path

import cooler
import numpy as np
import pandas as pd


def make_symmetric_counts(n_bins: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_bins, n_bins), dtype=np.int64)
    for row in range(n_bins):
        for col in range(row, n_bins):
            value = int(rng.integers(1, 6))
            counts[row, col] = value
            counts[col, row] = value
    return counts


def _cooler_frames(
    chrom_counts: dict[str, np.ndarray],
    resolution: int,
    weights: dict[str, np.ndarray] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bin_rows: list[dict[str, object]] = []
    pixel_rows: list[dict[str, int]] = []
    bin_offset = 0

    for chrom, counts in chrom_counts.items():
        n_bins = counts.shape[0]
        for local_bin in range(n_bins):
            row: dict[str, object] = {
                "chrom": chrom,
                "start": local_bin * resolution,
                "end": (local_bin + 1) * resolution,
            }
            if weights is not None:
                row["weight"] = float(weights[chrom][local_bin])
            bin_rows.append(row)

        for row_index in range(n_bins):
            for col_index in range(row_index, n_bins):
                count = int(counts[row_index, col_index])
                if count:
                    pixel_rows.append(
                        {
                            "bin1_id": bin_offset + row_index,
                            "bin2_id": bin_offset + col_index,
                            "count": count,
                        }
                    )
        bin_offset += n_bins

    bins = pd.DataFrame(bin_rows)
    pixels = pd.DataFrame(pixel_rows, columns=["bin1_id", "bin2_id", "count"])
    return bins, pixels


def write_cooler(
    path: Path,
    chrom_counts: dict[str, np.ndarray],
    *,
    resolution: int = 10,
    weights: dict[str, np.ndarray] | None = None,
    mode: str = "w",
) -> str:
    bins, pixels = _cooler_frames(chrom_counts, resolution, weights)
    uri = f"{path}::/resolutions/{resolution}" if mode == "a" else str(path)
    cooler.create_cooler(uri, bins, pixels, ordered=True, mode=mode)
    return str(path)
