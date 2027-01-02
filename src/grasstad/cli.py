from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from logging import INFO, Formatter, StreamHandler, getLogger
from pathlib import Path
from typing import Literal

import numpy as np

from grasstad import __version__
from grasstad.boundaries import (
    DEFAULT_ORIENTATION_THRESHOLD,
    build_candidate_pairs,
    build_pairs_by_scale,
    cluster_boundary_candidates,
    compute_boundary_orientation,
    compute_boundary_scores,
    filter_pairs_by_size,
    find_scale_minima,
)
from grasstad.dp import call_partition
from grasstad.frequency import (
    DEFAULT_NOISE_SCALE,
    fill_missing_diagonal_mean,
    find_informative_bins,
    frequency_zscore,
)
from grasstad.inputs import load_cooler
from grasstad.matrix import BandedMatrix, MaskedBandedScore
from grasstad.metadata import (
    CommandInfo,
    RunParameters,
    build_document,
    format_document,
    format_header,
    summarize_records,
)
from grasstad.output import make_record, records_from_forest, write_tsv
from grasstad.overlap import call_overlap, deduplicate_domains
from grasstad.types import ChromosomeData, ContactInput, DomainRecord

OrganizationMode = Literal["tree", "overlap"]
MetadataTarget = Literal["none", "header"] | Path

LOG = getLogger(__name__)
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging() -> None:
    formatter = Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    root_logger = getLogger()
    if not root_logger.handlers:
        root_logger.addHandler(StreamHandler(sys.stderr))
    for handler in root_logger.handlers:
        handler.setFormatter(formatter)
    root_logger.setLevel(INFO)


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
        "-o",
        "--output",
        default="-",
        metavar="PATH",
        help="Output TSV path. Default: write to stdout.",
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
        "--metadata",
        default="none",
        metavar="TARGET",
        help=(
            "Provenance output: none, header for a comment line before the TSV, "
            "or a .json filename. Default: none."
        ),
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
        "--penalty",
        type=float,
        default=0.1,
        help="TAD penalty in frequency z-score units. Default: 0.1.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=DEFAULT_NOISE_SCALE,
        help=(
            "Additive noise scale relative to the distance-1 diagonal standard deviation: "
            "tau = noise_scale * sigma_1. Default: 0.01; 0 disables the additive noise term."
        ),
    )
    parser.add_argument(
        "--minima-rank-radius",
        type=int,
        default=5,
        help=(
            "Local-minimum neighborhood half-width in ranked eligible boundary positions. "
            "Default: 5."
        ),
    )
    parser.add_argument(
        "--minima-prominence",
        type=float,
        default=1.96,
        help="Local-minimum prominence threshold in standard deviations. Default: 1.96.",
    )
    parser.add_argument(
        "--overlap-cluster-radius",
        type=int,
        default=5,
        help=(
            "Overlap mode only: maximum bin distance for clustering near-duplicate "
            "boundary candidates; 0 disables clustering. Default: 5."
        ),
    )
    parser.add_argument(
        "--overlap-orientation-threshold",
        type=float,
        default=DEFAULT_ORIENTATION_THRESHOLD,
        help=(
            "Overlap mode only: minimum normalized flank asymmetry |A-B|/(A+B) for "
            "classifying a boundary minimum as closing or opening; lower values are "
            "neutral. Default: 0.05."
        ),
    )
    parser.add_argument(
        "--max-neighbor-rank",
        type=int,
        default=5,
        help=(
            "Maximum boundary-rank difference for pairing local minima at one scale. Default: 5."
        ),
    )
    return parser


def _validate_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    if arguments.resolution is not None and arguments.resolution <= 0:
        parser.error("--resolution must be a positive integer")
    if arguments.min_size < 1:
        parser.error("--min-size must be at least 1")
    if arguments.max_size < arguments.min_size:
        parser.error("--max-size must be greater than or equal to --min-size")
    if arguments.minima_rank_radius < 1:
        parser.error("--minima-rank-radius must be at least 1")
    if not math.isfinite(arguments.minima_prominence) or arguments.minima_prominence < 0:
        parser.error("--minima-prominence must be a nonnegative finite number")
    if arguments.overlap_cluster_radius < 0:
        parser.error("--overlap-cluster-radius must be nonnegative")
    if (
        not math.isfinite(arguments.overlap_orientation_threshold)
        or not 0.0 <= arguments.overlap_orientation_threshold <= 1.0
    ):
        parser.error("--overlap-orientation-threshold must be a finite number between 0 and 1")
    if arguments.max_neighbor_rank < 1:
        parser.error("--max-neighbor-rank must be at least 1")
    if not math.isfinite(arguments.penalty) or arguments.penalty < 0:
        parser.error("--penalty must be a nonnegative finite number")
    if not math.isfinite(arguments.noise_scale) or arguments.noise_scale < 0:
        parser.error("--noise-scale must be a nonnegative finite number")
    if arguments.chroms is not None and not _parse_chroms(arguments.chroms):
        parser.error("--chroms must contain at least one chromosome name")
    try:
        metadata_target = _parse_metadata(arguments.metadata)
    except ValueError as exc:
        parser.error(str(exc))
    _validate_metadata_path(parser, arguments, metadata_target)


def _parse_metadata(value: str) -> MetadataTarget:
    if value == "none":
        return "none"
    if value == "header":
        return "header"
    path = Path(value)
    if not path.name.endswith(".json") or path.name == ".json":
        raise ValueError("--metadata must be none, header, or a filename ending in .json")
    return path


def _validate_metadata_path(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
    target: MetadataTarget,
) -> None:
    if not isinstance(target, Path):
        return
    if target.exists() and target.is_dir():
        parser.error(f"--metadata path is a directory: {target}")
    if not target.parent.is_dir():
        parser.error(f"--metadata parent directory does not exist: {target.parent}")
    resolved_target = target.resolve()
    if resolved_target == Path(arguments.input).resolve():
        parser.error("--metadata path must not be the input path")
    if arguments.output != "-" and resolved_target == Path(arguments.output).resolve():
        parser.error("--metadata path must not be the output path")


def _parse_chroms(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


@dataclass(frozen=True)
class _PreparedChromosome:
    minima: np.ndarray
    score: MaskedBandedScore
    boundary_scores: np.ndarray
    frequency: BandedMatrix
    informative: np.ndarray


def _prepare_chromosome(
    chromosome: ChromosomeData, arguments: argparse.Namespace
) -> _PreparedChromosome:
    name = chromosome.info.name
    informative = find_informative_bins(chromosome.counts)
    frequency = fill_missing_diagonal_mean(chromosome.counts)
    boundary_scores = compute_boundary_scores(
        frequency,
        arguments.max_size,
        informative=informative,
    )
    minima = find_scale_minima(
        boundary_scores,
        arguments.minima_rank_radius,
        arguments.minima_prominence,
        informative=informative,
    )
    zscore = frequency_zscore(
        frequency,
        informative,
        noise_scale=arguments.noise_scale,
    )
    LOG.debug("Prepared boundaries and DP score on %s", name)
    return _PreparedChromosome(
        minima=minima,
        score=MaskedBandedScore.from_mask(zscore, informative),
        boundary_scores=boundary_scores,
        frequency=frequency,
        informative=informative,
    )


def _call_tree_mode(
    contact_input: ContactInput, arguments: argparse.Namespace
) -> list[DomainRecord]:
    records: list[DomainRecord] = []
    next_tad_id = 1
    for chromosome in contact_input.chromosomes:
        name = chromosome.info.name
        LOG.info("Calling tree TADs on %s (%d bins)", name, chromosome.info.n_bins)
        prepared = _prepare_chromosome(chromosome, arguments)
        pairs = build_candidate_pairs(
            prepared.minima,
            chromosome.info.n_bins,
            max_neighbor_rank=arguments.max_neighbor_rank,
        )
        LOG.debug("Calling partition TAD tree on %s", name)
        roots = call_partition(
            prepared.score,
            pairs,
            penalty=arguments.penalty,
            min_size=arguments.min_size,
            max_size=arguments.max_size,
        )
        chromosome_records, next_tad_id = records_from_forest(
            chromosome.info,
            roots,
            first_tad_id=next_tad_id,
        )
        LOG.info("Called %d TADs on %s", len(chromosome_records), name)
        records.extend(chromosome_records)
    return records


def _call_overlap_mode(
    contact_input: ContactInput, arguments: argparse.Namespace
) -> list[DomainRecord]:
    records: list[DomainRecord] = []
    next_tad_id = 1
    for chromosome in contact_input.chromosomes:
        name = chromosome.info.name
        LOG.info("Calling overlap TADs on %s (%d bins)", name, chromosome.info.n_bins)
        prepared = _prepare_chromosome(chromosome, arguments)
        orientation = compute_boundary_orientation(
            prepared.frequency,
            prepared.minima,
            informative=prepared.informative,
        )
        boundary_clusters = cluster_boundary_candidates(
            prepared.boundary_scores,
            prepared.minima,
            orientation,
            arguments.minima_rank_radius,
            arguments.overlap_cluster_radius,
            informative=prepared.informative,
            orientation_threshold=arguments.overlap_orientation_threshold,
        )
        pairs_by_scale = [
            filter_pairs_by_size(
                pairs,
                arguments.min_size,
                arguments.max_size,
            )
            for pairs in build_pairs_by_scale(
                prepared.minima,
                chromosome.info.n_bins,
                max_neighbor_rank=arguments.max_neighbor_rank,
            )
        ]
        LOG.debug("Calling overlapping domains on %s", name)
        domains = deduplicate_domains(
            call_overlap(
                prepared.score,
                pairs_by_scale,
                penalty=arguments.penalty,
            ),
            boundary_clusters,
        )
        LOG.info("Called %d overlapping TADs on %s", len(domains), name)
        for domain in domains:
            records.append(
                make_record(
                    chromosome.info,
                    start_bin_local=domain.start_bin,
                    end_bin_local=domain.end_bin,
                    tad_id=next_tad_id,
                    parent_id=None,
                    tad_level=1,
                    tad_mean=domain.mean,
                    tad_score=domain.score,
                )
            )
            next_tad_id += 1
    return records


def main(argv: Sequence[str] | None = None) -> int:
    start_time = time.monotonic()
    command_arguments = tuple(sys.argv[1:] if argv is None else argv)
    configure_logging()
    parser = build_parser()
    arguments = parser.parse_args(argv)
    _validate_arguments(parser, arguments)
    metadata_target = _parse_metadata(arguments.metadata)
    chromosome_names = _parse_chroms(arguments.chroms)
    LOG.info("Loading contact matrix from %s", arguments.input)

    try:
        contact_input = load_cooler(
            arguments.input,
            resolution=arguments.resolution,
            chromosomes=chromosome_names,
            no_balance=arguments.no_balance,
            band_width=2 * arguments.max_size,
        )
        LOG.info("Calling TADs in %s mode", arguments.mode)
        if arguments.mode == "tree":
            records = _call_tree_mode(contact_input, arguments)
        else:
            records = _call_overlap_mode(contact_input, arguments)
        metadata: dict[str, object] | None = None
        if metadata_target != "none":
            metadata = build_document(
                version=__version__,
                command=CommandInfo("grasstad", command_arguments),
                parameters=RunParameters(
                    input_path=contact_input.path,
                    cooler_uri=contact_input.cooler_uri,
                    output_path=arguments.output,
                    mode=arguments.mode,
                    resolution_bp=contact_input.resolution,
                    chromosomes=tuple(
                        chromosome.info.name for chromosome in contact_input.chromosomes
                    ),
                    balanced=contact_input.balanced,
                    weight_name=contact_input.weight_name,
                    band_width_bins=2 * arguments.max_size,
                    min_size_bins=arguments.min_size,
                    max_size_bins=arguments.max_size,
                    minima_rank_radius=arguments.minima_rank_radius,
                    minima_prominence_sd=arguments.minima_prominence,
                    overlap_cluster_radius_bins=arguments.overlap_cluster_radius,
                    overlap_orientation_threshold=arguments.overlap_orientation_threshold,
                    max_neighbor_rank=arguments.max_neighbor_rank,
                    penalty_zscore=arguments.penalty,
                    noise_scale=arguments.noise_scale,
                ),
                stats=summarize_records(
                    records,
                    chromosomes=len(contact_input.chromosomes),
                    bins=sum(chromosome.info.n_bins for chromosome in contact_input.chromosomes),
                ),
                created_at=datetime.now(UTC),
                processing_seconds=time.monotonic() - start_time,
            )
        LOG.info("Writing TADs to %s", arguments.output)
        metadata_header = (
            format_header(metadata)
            if metadata is not None and metadata_target == "header"
            else None
        )
        write_tsv(records, arguments.output, metadata_header=metadata_header)
        if isinstance(metadata_target, Path) and metadata is not None:
            metadata_target.write_text(format_document(metadata), encoding="utf-8")
        LOG.info("Emitted %d TADs", len(records))
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"grasstad: error: {exc}", file=sys.stderr)
        return 1
    return 0


def entry(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and report Ctrl-C exit to the parent as death by SIGINT."""
    try:
        return main(argv)
    except KeyboardInterrupt:
        try:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGINT)
        except ValueError:
            # Exit anyway
            pass
        return 130
