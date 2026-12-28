from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Literal

OrganizationMode = Literal["tree", "overlap"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grasstad",
        description="Call hierarchical or overlapping TADs from a Hi-C contact matrix.",
    )
    parser.add_argument(
        "input",
        metavar="INPUT",
        help="Path to a .cool or .mcool contact matrix.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help=(
            "Bin size in bp. Required for multi-resolution .mcool files; "
            "selects the resolution for other cooler inputs."
        ),
    )
    parser.add_argument(
        "--chroms",
        default=None,
        metavar="CHR[,CHR...]",
        help="Comma-separated list of chromosomes to process. Defaults to all.",
    )
    parser.add_argument(
        "--no-balance",
        action="store_true",
        help="Use raw counts instead of cooler balancing weights when available.",
    )
    parser.add_argument(
        "--mode",
        choices=("tree", "overlap"),
        default="tree",
        help="Output nested domains as a tree or flat overlapping domains.",
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=3,
        help="Minimum TAD size in bins. Default: 3.",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=200,
        help="Maximum TAD size in bins. Default: 200.",
    )
    parser.add_argument(
        "--lsize",
        type=int,
        default=5,
        help="Local-minimum neighborhood radius in bins. Default: 5.",
    )
    parser.add_argument(
        "--ldiff",
        type=float,
        default=1.96,
        help="Local-minimum significance threshold in standard deviations. Default: 1.96.",
    )
    parser.add_argument(
        "--penalty",
        type=float,
        default=0.1,
        help="TAD penalty in log2(O/E) units. Default: 0.1.",
    )
    parser.add_argument(
        "--pseudocount",
        type=float,
        default=None,
        help="Pseudocount added to observed and expected counts. Default: minimum positive count.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="-",
        metavar="PATH",
        help="Output TSV path. Default: write to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    raise NotImplementedError("TAD calling pipeline is not implemented yet")
