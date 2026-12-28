from __future__ import annotations

import csv
import sys
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path
from typing import TextIO

from grasstad.types import ChromosomeInfo, DomainRecord, TadNode

LOG = getLogger(__name__)

HEADER = (
    "chrom",
    "start",
    "end",
    "start_bin",
    "end_bin",
    "start_bin_local",
    "end_bin_local",
    "tad_id",
    "parent_id",
    "tad_level",
    "tad_mean",
    "tad_score",
)


def bin_interval_to_bp(
    start_bin: int,
    end_bin: int,
    *,
    resolution: int,
    n_bins: int,
    chrom_length: int,
) -> tuple[int, int]:
    """Convert inclusive boundary bins to half-open bp coordinates."""
    start = 0 if start_bin == 0 else ((2 * start_bin + 1) * resolution) // 2
    end = chrom_length if end_bin == n_bins - 1 else ((2 * end_bin + 1) * resolution) // 2
    return start, min(end, chrom_length)


def make_record(
    info: ChromosomeInfo,
    *,
    start_bin_local: int,
    end_bin_local: int,
    tad_id: int,
    parent_id: int | None,
    tad_level: int,
    tad_mean: float,
    tad_score: float,
) -> DomainRecord:
    start, end = bin_interval_to_bp(
        start_bin_local,
        end_bin_local,
        resolution=info.resolution,
        n_bins=info.n_bins,
        chrom_length=info.length,
    )
    return DomainRecord(
        chrom=info.name,
        start=start,
        end=end,
        start_bin=info.bin_offset + start_bin_local,
        end_bin=info.bin_offset + end_bin_local,
        start_bin_local=start_bin_local,
        end_bin_local=end_bin_local,
        tad_id=tad_id,
        parent_id=parent_id,
        tad_level=tad_level,
        tad_mean=tad_mean,
        tad_score=tad_score,
    )


def records_from_forest(
    info: ChromosomeInfo,
    roots: Sequence[TadNode],
    *,
    first_tad_id: int = 1,
) -> tuple[list[DomainRecord], int]:
    """Assign IDs to a TAD forest and produce output records."""
    records: list[DomainRecord] = []
    next_tad_id = first_tad_id

    def visit(node: TadNode, parent_id: int | None, level: int) -> None:
        nonlocal next_tad_id
        tad_id = next_tad_id
        next_tad_id += 1
        records.append(
            make_record(
                info,
                start_bin_local=node.start_bin,
                end_bin_local=node.end_bin,
                tad_id=tad_id,
                parent_id=parent_id,
                tad_level=level,
                tad_mean=node.mean,
                tad_score=node.score,
            )
        )
        for child in node.children:
            visit(child, tad_id, level + 1)

    for root in roots:
        visit(root, None, 1)

    records.sort(
        key=lambda record: (record.start_bin_local, record.end_bin_local, record.tad_level)
    )
    return records, next_tad_id


def write_domains(
    records: Sequence[DomainRecord],
    handle: TextIO,
    *,
    metadata_header: str | None = None,
) -> None:
    """Write domain records as a header-led TSV table."""
    if metadata_header is not None:
        handle.write(metadata_header)
    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
    writer.writerow(HEADER)
    for record in records:
        parent_id = "NA" if record.parent_id is None else str(record.parent_id)
        writer.writerow(
            (
                record.chrom,
                record.start,
                record.end,
                record.start_bin,
                record.end_bin,
                record.start_bin_local,
                record.end_bin_local,
                record.tad_id,
                parent_id,
                record.tad_level,
                f"{record.tad_mean:.6g}",
                f"{record.tad_score:.6g}",
            )
        )


def write_tsv(
    records: Sequence[DomainRecord],
    output_path: str | Path = "-",
    *,
    metadata_header: str | None = None,
) -> None:
    """Write records to a file path, or to stdout when the path is '-'."""
    if str(output_path) == "-":
        write_domains(records, sys.stdout, metadata_header=metadata_header)
        LOG.info("Wrote %d rows to stdout", len(records))
        return
    with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
        write_domains(records, handle, metadata_header=metadata_header)
    LOG.info("Wrote %d rows to %s", len(records), output_path)
