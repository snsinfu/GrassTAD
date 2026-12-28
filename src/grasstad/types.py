from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from grasstad.matrix import BandedMatrix


@dataclass(frozen=True)
class ChromosomeInfo:
    name: str
    resolution: int
    n_bins: int
    bin_offset: int
    length: int


@dataclass
class ChromosomeData:
    info: ChromosomeInfo
    counts: BandedMatrix
    expected: np.ndarray | None = None
    log_oe: BandedMatrix | None = None


@dataclass
class ContactInput:
    path: str
    cooler_uri: str
    resolution: int
    balanced: bool
    weight_name: str | None
    chromosomes: list[ChromosomeData] = field(default_factory=list)


@dataclass
class TadNode:
    start_bin: int
    end_bin: int
    mean: float
    score: float
    children: list[TadNode] = field(default_factory=list)
