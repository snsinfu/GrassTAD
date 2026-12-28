from __future__ import annotations

import warnings
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path

import cooler
import numpy as np

from grasstad.matrix import BandedMatrix
from grasstad.types import ChromosomeData, ChromosomeInfo, ContactInput

LOG = getLogger(__name__)


def _list_resolution_groups(path: Path) -> dict[int, str]:
    groups = cooler.fileops.list_coolers(str(path))
    resolutions: dict[int, str] = {}
    for group in groups:
        name = group.rstrip("/").rsplit("/", 1)[-1]
        if name.isdigit():
            resolutions[int(name)] = group
    return resolutions


def _resolve_cooler_uri(path: Path, resolution: int | None) -> tuple[str, int]:
    path_text = str(path)
    if cooler.fileops.is_cooler(path_text):
        clr = cooler.Cooler(path_text)
        if clr.binsize is None:
            raise ValueError(f"cooler {path} has no bin size")
        actual_resolution = int(clr.binsize)
        if resolution is not None and resolution != actual_resolution:
            raise ValueError(
                f"requested resolution {resolution} does not match "
                f"cooler resolution {actual_resolution}"
            )
        return path_text, actual_resolution

    try:
        resolutions = _list_resolution_groups(path)
    except OSError as exc:
        raise ValueError(f"{path} is not a cooler file") from exc
    if not resolutions:
        raise ValueError(f"no cooler data found in {path}")

    if resolution is None:
        if len(resolutions) != 1:
            available = ", ".join(str(value) for value in sorted(resolutions))
            raise ValueError(
                f"multiple resolutions found; select one with --resolution ({available})"
            )
        resolution = next(iter(resolutions))

    if resolution not in resolutions:
        available = ", ".join(str(value) for value in sorted(resolutions))
        raise ValueError(f"resolution {resolution} not found; available resolutions: {available}")

    group = resolutions[resolution]
    return f"{path_text}::{group}", resolution


def _select_chromosomes(available: Sequence[str], requested: Sequence[str] | None) -> list[str]:
    if requested is None:
        return list(available)

    requested_set = {name.strip() for name in requested if name.strip()}
    if not requested_set:
        raise ValueError("--chroms must contain at least one chromosome name")

    unknown = sorted(requested_set.difference(available))
    if unknown:
        raise ValueError(
            f"unknown chromosome(s): {', '.join(unknown)}; available: {', '.join(available)}"
        )

    return [name for name in available if name in requested_set]


def _band_from_sparse(
    clr: cooler.Cooler,
    chromosome: str,
    *,
    balance: bool,
    band_width: int,
    n_bins: int,
) -> BandedMatrix:
    sparse = clr.matrix(balance=balance, sparse=True).fetch(chromosome)
    coo = sparse.tocoo()

    upper = coo.row <= coo.col
    row = coo.row[upper]
    col = coo.col[upper]
    distance = col - row
    keep = distance <= band_width
    values = np.zeros((n_bins, band_width + 1), dtype=np.float64)
    if row.size:
        np.add.at(
            values,
            (row[keep], distance[keep]),
            coo.data[upper][keep].astype(np.float64, copy=False),
        )
    return BandedMatrix(values=values, n_bins=n_bins, band_width=band_width)


def load_cooler(
    path: str | Path,
    *,
    resolution: int | None,
    chromosomes: Sequence[str] | None,
    no_balance: bool,
    band_width: int,
) -> ContactInput:
    """Load selected chromosomes from a cooler file into banded matrices."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")

    cooler_uri, selected_resolution = _resolve_cooler_uri(input_path, resolution)
    clr = cooler.Cooler(cooler_uri)
    selected_names = _select_chromosomes(clr.chromnames, chromosomes)
    LOG.info(
        "Selected %d chromosome(s) at %d bp resolution",
        len(selected_names),
        selected_resolution,
    )

    has_weight_column = "weight" in clr.bins().columns
    if not no_balance and not has_weight_column:
        warnings.warn(
            "input has no balancing weights; using raw counts",
            UserWarning,
            stacklevel=2,
        )
    use_balance = not no_balance and has_weight_column
    weight_name = "weight" if use_balance else None

    chromosome_data: list[ChromosomeData] = []
    for name in selected_names:
        bin_start, bin_end = clr.extent(name)
        n_bins = int(bin_end - bin_start)
        info = ChromosomeInfo(
            name=str(name),
            resolution=selected_resolution,
            n_bins=n_bins,
            bin_offset=int(bin_start),
            length=int(clr.chromsizes[name]),
        )
        counts = _band_from_sparse(
            clr,
            str(name),
            balance=use_balance,
            band_width=band_width,
            n_bins=n_bins,
        )
        LOG.debug("Loaded %s with %d bins", name, n_bins)
        chromosome_data.append(ChromosomeData(info=info, counts=counts))

    return ContactInput(
        path=str(input_path),
        cooler_uri=cooler_uri,
        resolution=selected_resolution,
        balanced=use_balance,
        weight_name=weight_name,
        chromosomes=chromosome_data,
    )
