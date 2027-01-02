from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from grasstad.metadata import (
    SCHEMA_VERSION,
    CommandInfo,
    RunParameters,
    RunStats,
    build_document,
    format_document,
    format_header,
    summarize_records,
)
from grasstad.types import DomainRecord


def make_record(
    *,
    tad_id: int,
    tad_level: int,
    parent_id: int | None = None,
) -> DomainRecord:
    return DomainRecord(
        chrom="chr1",
        start=0,
        end=100,
        start_bin=0,
        end_bin=1,
        start_bin_local=0,
        end_bin_local=1,
        tad_id=tad_id,
        parent_id=parent_id,
        tad_level=tad_level,
        tad_mean=0.0,
        tad_score=0.0,
    )


def make_parameters() -> RunParameters:
    return RunParameters(
        input_path="matrix.cool",
        cooler_uri="matrix.cool::/resolutions/1000",
        output_path="-",
        mode="tree",
        resolution_bp=1000,
        chromosomes=("chr1", "chr2"),
        balanced=False,
        weight_name=None,
        band_width_bins=400,
        min_size_bins=3,
        max_size_bins=200,
        minima_rank_radius=5,
        minima_prominence_sd=1.96,
        overlap_cluster_radius_bins=5,
        overlap_orientation_threshold=0.05,
        max_neighbor_rank=5,
        penalty_zscore=0.1,
        noise_scale=0.01,
    )


def make_document(
    stats: RunStats | None = None,
) -> dict[str, object]:
    if stats is None:
        stats = RunStats(chromosomes=2, bins=20, tads=3, tads_by_level=((1, 1), (2, 2)))
    return build_document(
        version="1.2.3",
        command=CommandInfo("grasstad", ("matrix.cool", "--metadata", "header")),
        parameters=make_parameters(),
        stats=stats,
        created_at=datetime(2026, 12, 28, 15, 4, 5, 123456, tzinfo=UTC),
        processing_seconds=1.25,
    )


def test_summarize_records_counts_levels() -> None:
    records = [
        make_record(tad_id=1, tad_level=1),
        make_record(tad_id=2, tad_level=2, parent_id=1),
        make_record(tad_id=3, tad_level=2, parent_id=1),
    ]

    stats = summarize_records(records, chromosomes=1, bins=20)

    assert stats == RunStats(chromosomes=1, bins=20, tads=3, tads_by_level=((1, 1), (2, 2)))


def test_summarize_records_handles_no_records() -> None:
    stats = summarize_records([], chromosomes=0, bins=0)

    assert stats == RunStats(chromosomes=0, bins=0, tads=0, tads_by_level=())


def test_build_document_contains_resolved_parameters_and_stats() -> None:
    document = make_document()

    assert document == {
        "schema_version": SCHEMA_VERSION,
        "generator": {"name": "grasstad", "version": "1.2.3"},
        "created_at": "2026-12-28T15:04:05Z",
        "processing_seconds": 1.25,
        "command": {
            "program": "grasstad",
            "arguments": ["matrix.cool", "--metadata", "header"],
        },
        "parameters": {
            "input_path": "matrix.cool",
            "cooler_uri": "matrix.cool::/resolutions/1000",
            "output_path": "-",
            "mode": "tree",
            "resolution_bp": 1000,
            "chromosomes": ["chr1", "chr2"],
            "balanced": False,
            "weight_name": None,
            "band_width_bins": 400,
            "min_size_bins": 3,
            "max_size_bins": 200,
            "minima_rank_radius": 5,
            "minima_prominence_sd": 1.96,
            "overlap_cluster_radius_bins": 5,
            "overlap_orientation_threshold": 0.05,
            "max_neighbor_rank": 5,
            "penalty_zscore": 0.1,
            "noise_scale": 0.01,
        },
        "stats": {
            "chromosomes": 2,
            "bins": 20,
            "tads": 3,
            "tads_by_level": {"1": 1, "2": 2},
        },
    }


def test_format_header_is_one_compact_comment_line() -> None:
    document = make_document()
    document["command"] = {
        "program": "grasstad",
        "arguments": ["matrix.cool", "--note", "line one\nline two"],
    }

    line = format_header(document)

    assert line.startswith("# {")
    assert line.endswith("}\n")
    assert line.count("\n") == 1
    assert json.loads(line[2:]) == document
    assert ": " not in line.split('"arguments"')[1]


def test_format_document_is_indented_and_ends_with_newline() -> None:
    document = make_document()

    text = format_document(document)

    assert text.startswith('{\n  "schema_version": 1,')
    assert text.endswith("\n")
    assert json.loads(text) == document


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_build_document_rejects_invalid_processing_time(value: float) -> None:
    with pytest.raises(ValueError, match="processing time"):
        build_document(
            version="1.2.3",
            command=CommandInfo("grasstad", ()),
            parameters=make_parameters(),
            stats=RunStats(0, 0, 0, ()),
            created_at=datetime.now(UTC),
            processing_seconds=value,
        )


def test_build_document_rejects_naive_timestamp() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        build_document(
            version="1.2.3",
            command=CommandInfo("grasstad", ()),
            parameters=make_parameters(),
            stats=RunStats(0, 0, 0, ()),
            created_at=datetime(2026, 12, 28, 15, 4, 5),
            processing_seconds=0.0,
        )
