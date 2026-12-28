from __future__ import annotations

import io
from pathlib import Path

import pytest

from grasstad.output import (
    HEADER,
    bin_interval_to_bp,
    make_record,
    records_from_forest,
    write_domains,
    write_tsv,
)
from grasstad.types import ChromosomeInfo, TadNode


def test_bin_interval_to_bp_uses_boundary_midpoints() -> None:
    first_start, first_end = bin_interval_to_bp(2, 5, resolution=10, n_bins=10, chrom_length=100)
    second_start, second_end = bin_interval_to_bp(5, 8, resolution=10, n_bins=10, chrom_length=100)

    assert first_start == 25
    assert first_end == 55
    assert second_start == 55
    assert second_end == 85
    assert first_end == second_start

    assert bin_interval_to_bp(0, 2, resolution=10, n_bins=10, chrom_length=100) == (
        0,
        25,
    )
    assert bin_interval_to_bp(7, 9, resolution=10, n_bins=10, chrom_length=100) == (
        75,
        100,
    )
    assert bin_interval_to_bp(1, 3, resolution=5, n_bins=10, chrom_length=50) == (
        7,
        17,
    )


def test_bin_interval_to_bp_clamps_to_chromosome_length() -> None:
    assert bin_interval_to_bp(1, 10, resolution=10, n_bins=12, chrom_length=95) == (
        15,
        95,
    )


def test_records_from_forest_assigns_hierarchy_and_coordinates() -> None:
    info = ChromosomeInfo(
        name="chr1",
        resolution=10,
        n_bins=10,
        bin_offset=50,
        length=100,
    )
    root_one = TadNode(
        start_bin=0,
        end_bin=4,
        mean=1.5,
        score=0.5,
        children=[
            TadNode(start_bin=0, end_bin=2, mean=2.0, score=0.4),
            TadNode(start_bin=2, end_bin=4, mean=1.8, score=0.3),
        ],
    )
    root_two = TadNode(start_bin=5, end_bin=9, mean=1.2, score=0.2)

    records, next_id = records_from_forest(info, [root_one, root_two])

    assert next_id == 5
    assert [record.tad_id for record in records] == [2, 1, 3, 4]
    assert [record.tad_level for record in records] == [2, 1, 2, 1]
    assert [record.parent_id for record in records] == [1, None, 1, None]
    assert [record.start_bin_local for record in records] == [0, 0, 2, 5]
    assert [record.end_bin_local for record in records] == [2, 4, 4, 9]
    assert [record.start_bin for record in records] == [50, 50, 52, 55]
    assert [record.end_bin for record in records] == [52, 54, 54, 59]
    assert [(record.start, record.end) for record in records] == [
        (0, 25),
        (0, 45),
        (25, 45),
        (55, 100),
    ]

    continued, next_id = records_from_forest(info, [root_two], first_tad_id=10)
    assert continued[0].tad_id == 10
    assert next_id == 11


def test_make_record_clamps_end() -> None:
    info = ChromosomeInfo(
        name="chr1",
        resolution=10,
        n_bins=12,
        bin_offset=0,
        length=95,
    )
    record = make_record(
        info,
        start_bin_local=1,
        end_bin_local=10,
        tad_id=1,
        parent_id=None,
        tad_level=1,
        tad_mean=0.5,
        tad_score=0.25,
    )
    assert record.start == 15
    assert record.end == 95


def test_write_domains_header_and_rows() -> None:
    info = ChromosomeInfo(
        name="chr1",
        resolution=10,
        n_bins=10,
        bin_offset=50,
        length=100,
    )
    node = TadNode(start_bin=2, end_bin=5, mean=0.8, score=0.7)
    records, _ = records_from_forest(info, [node])
    handle = io.StringIO()

    write_domains(records, handle)

    lines = handle.getvalue().splitlines()
    assert lines[0] == "\t".join(HEADER)
    columns = lines[1].split("\t")
    assert columns[:10] == [
        "chr1",
        "25",
        "55",
        "52",
        "55",
        "2",
        "5",
        "1",
        "NA",
        "1",
    ]
    assert float(columns[10]) == pytest.approx(0.8)
    assert float(columns[11]) == pytest.approx(0.7)


def test_write_tsv_to_path_and_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    info = ChromosomeInfo(
        name="chr1",
        resolution=10,
        n_bins=10,
        bin_offset=0,
        length=100,
    )
    records, _ = records_from_forest(
        info,
        [TadNode(start_bin=2, end_bin=5, mean=0.8, score=0.7)],
    )
    output_path = tmp_path / "out.tsv"

    write_tsv(records, output_path)
    content = output_path.read_text()
    assert content.splitlines()[0] == "\t".join(HEADER)

    write_tsv(records, "-")
    stdout = capsys.readouterr().out
    assert stdout == content
