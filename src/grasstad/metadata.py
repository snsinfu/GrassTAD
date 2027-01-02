from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from grasstad.types import DomainRecord

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CommandInfo:
    program: str
    arguments: tuple[str, ...]


@dataclass(frozen=True)
class RunParameters:
    """Immutable effective settings; tuple fields are serialized as JSON arrays."""

    input_path: str
    cooler_uri: str
    output_path: str
    mode: str
    resolution_bp: int
    chromosomes: tuple[str, ...]
    balanced: bool
    weight_name: str | None
    band_width_bins: int
    min_size_bins: int
    max_size_bins: int
    minima_rank_radius: int
    minima_prominence_sd: float
    overlap_cluster_radius_bins: int
    overlap_orientation_threshold: float
    max_neighbor_rank: int
    penalty_zscore: float
    noise_scale: float


@dataclass(frozen=True)
class RunStats:
    """Immutable run counts; level pairs become a JSON object when serialized."""

    chromosomes: int
    bins: int
    tads: int
    tads_by_level: tuple[tuple[int, int], ...]


def summarize_records(
    records: Sequence[DomainRecord],
    *,
    chromosomes: int,
    bins: int,
) -> RunStats:
    """Summarize emitted records for metadata."""
    level_counts = Counter(record.tad_level for record in records)
    return RunStats(
        chromosomes=chromosomes,
        bins=bins,
        tads=len(records),
        tads_by_level=tuple(sorted(level_counts.items())),
    )


def _format_timestamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("metadata timestamp must be timezone-aware")
    utc_value = value.astimezone(UTC).replace(microsecond=0)
    return utc_value.isoformat().replace("+00:00", "Z")


def build_document(
    *,
    version: str,
    command: CommandInfo,
    parameters: RunParameters,
    stats: RunStats,
    created_at: datetime,
    processing_seconds: float,
) -> dict[str, object]:
    """Build the metadata document in its stable serialization order."""
    if not math.isfinite(processing_seconds) or processing_seconds < 0:
        raise ValueError("processing time must be a nonnegative finite number")
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": {"name": "grasstad", "version": version},
        "created_at": _format_timestamp(created_at),
        "processing_seconds": processing_seconds,
        "command": {
            "program": command.program,
            "arguments": list(command.arguments),
        },
        "parameters": {
            "input_path": parameters.input_path,
            "cooler_uri": parameters.cooler_uri,
            "output_path": parameters.output_path,
            "mode": parameters.mode,
            "resolution_bp": parameters.resolution_bp,
            "chromosomes": list(parameters.chromosomes),
            "balanced": parameters.balanced,
            "weight_name": parameters.weight_name,
            "band_width_bins": parameters.band_width_bins,
            "min_size_bins": parameters.min_size_bins,
            "max_size_bins": parameters.max_size_bins,
            "minima_rank_radius": parameters.minima_rank_radius,
            "minima_prominence_sd": parameters.minima_prominence_sd,
            "overlap_cluster_radius_bins": parameters.overlap_cluster_radius_bins,
            "overlap_orientation_threshold": parameters.overlap_orientation_threshold,
            "max_neighbor_rank": parameters.max_neighbor_rank,
            "penalty_zscore": parameters.penalty_zscore,
            "noise_scale": parameters.noise_scale,
        },
        "stats": {
            "chromosomes": stats.chromosomes,
            "bins": stats.bins,
            "tads": stats.tads,
            "tads_by_level": {str(level): count for level, count in stats.tads_by_level},
        },
    }


def format_header(document: dict[str, object]) -> str:
    """Serialize a document as one comment line before a TSV header."""
    return (
        "# "
        + json.dumps(document, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def format_document(document: dict[str, object]) -> str:
    """Serialize a document as indented JSON with a trailing newline."""
    return json.dumps(document, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
