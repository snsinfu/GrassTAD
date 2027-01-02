from __future__ import annotations

import json
import logging
import re
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from grasstad import __version__
from grasstad.boundaries import (
    build_candidate_pairs,
    build_pairs_by_scale,
    cluster_boundary_candidates,
    compute_boundary_orientation,
    compute_boundary_scores,
    find_scale_minima,
)
from grasstad.cli import LOG_DATE_FORMAT, LOG_FORMAT, build_parser, main
from grasstad.matrix import BandedMatrix
from grasstad.output import HEADER
from tests.helpers import write_cooler


def make_block_counts(n_bins: int, blocks: list[tuple[int, int]]) -> np.ndarray:
    rng = np.random.default_rng(1)
    upper = rng.integers(1, 4, size=(n_bins, n_bins), dtype=np.int64)
    counts = np.triu(upper) + np.triu(upper, 1).T
    for start, end in blocks:
        counts[start : end + 1, start : end + 1] = 20
    return counts


def make_noisy_block_counts(n_bins: int, blocks: list[tuple[int, int]]) -> np.ndarray:
    rng = np.random.default_rng(0)
    upper = rng.integers(1, 4, size=(n_bins, n_bins), dtype=np.int64)
    counts = np.triu(upper) + np.triu(upper, 1).T
    for start, end in blocks:
        counts[start : end + 1, start : end + 1] = 20
    return counts


def test_help_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    stdout = capsys.readouterr().out
    assert "usage: grasstad" in stdout
    assert "--mode" in stdout


def test_parser_defaults() -> None:
    arguments = build_parser().parse_args(["matrix.mcool"])

    assert arguments.input == "matrix.mcool"
    assert arguments.mode == "tree"
    assert arguments.min_size == 3
    assert arguments.max_size == 200
    assert arguments.minima_rank_radius == 5
    assert arguments.minima_prominence == pytest.approx(1.96)
    assert arguments.penalty == pytest.approx(0.1)
    assert arguments.noise_scale == pytest.approx(0.01)
    assert arguments.overlap_cluster_radius == 5
    assert arguments.overlap_orientation_threshold == pytest.approx(0.05)
    assert arguments.max_neighbor_rank == 5
    assert arguments.output == "-"
    assert arguments.metadata == "none"


def test_parser_accepts_custom_noise_scale() -> None:
    arguments = build_parser().parse_args(["matrix.mcool", "--noise-scale", "0.0"])

    assert arguments.noise_scale == 0.0


def test_parser_accepts_custom_max_neighbor_rank() -> None:
    arguments = build_parser().parse_args(["matrix.mcool", "--max-neighbor-rank", "9"])

    assert arguments.max_neighbor_rank == 9


def test_parser_accepts_custom_overlap_options() -> None:
    arguments = build_parser().parse_args(
        [
            "matrix.mcool",
            "--overlap-cluster-radius",
            "3",
            "--overlap-orientation-threshold",
            "0.2",
        ]
    )

    assert arguments.overlap_cluster_radius == 3
    assert arguments.overlap_orientation_threshold == pytest.approx(0.2)


def test_invalid_overlap_options_are_argument_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["matrix.mcool", "--overlap-cluster-radius", "-1"])
    assert "--overlap-cluster-radius must be nonnegative" in capsys.readouterr().err

    for value in ("-0.1", "1.1", "nan", "inf"):
        with pytest.raises(SystemExit):
            main(["matrix.mcool", "--overlap-orientation-threshold", value])
        assert (
            "--overlap-orientation-threshold must be a finite number between 0 and 1"
            in capsys.readouterr().err
        )


def test_merge_radius_option_is_no_longer_accepted() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["matrix.mcool", "--merge-radius", "5"])


def test_invalid_noise_scale_is_an_argument_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for value in ("-0.1", "nan", "inf"):
        with pytest.raises(SystemExit):
            main(["matrix.mcool", "--noise-scale", value])
        assert "--noise-scale must be a nonnegative finite number" in capsys.readouterr().err


def test_invalid_minima_options_are_argument_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["matrix.mcool", "--minima-rank-radius", "0"])
    assert "--minima-rank-radius must be at least 1" in capsys.readouterr().err

    for value in ("-0.1", "nan", "inf"):
        with pytest.raises(SystemExit):
            main(["matrix.mcool", "--minima-prominence", value])
        assert "--minima-prominence must be a nonnegative finite number" in capsys.readouterr().err


def test_invalid_max_neighbor_rank_is_argument_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for value in ("0", "-1"):
        with pytest.raises(SystemExit):
            main(["matrix.mcool", "--max-neighbor-rank", value])
        assert "--max-neighbor-rank must be at least 1" in capsys.readouterr().err


def test_pseudocount_option_is_no_longer_accepted() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["matrix.mcool", "--pseudocount", "1e-4"])


def test_legacy_lsize_and_ldiff_options_are_no_longer_accepted() -> None:
    for option, value in (("--lsize", "2"), ("--ldiff", "1.0")):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["matrix.mcool", option, value])


def test_tree_mode_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    counts = make_block_counts(12, [(0, 5), (6, 11)])
    write_cooler(path, {"chr1": counts})
    output_path = tmp_path / "out.tsv"

    exit_code = main(
        [
            str(path),
            "--no-balance",
            "--min-size",
            "3",
            "--max-size",
            "8",
            "--minima-rank-radius",
            "2",
            "--minima-prominence",
            "1.0",
            "--penalty",
            "0.1",
            "-o",
            str(output_path),
        ]
    )

    assert exit_code == 0
    lines = output_path.read_text().splitlines()
    assert lines[0].split("\t") == list(HEADER)
    rows = [line.split("\t") for line in lines[1:]]
    assert rows
    assert all(len(row) == len(HEADER) for row in rows)
    assert {row[0] for row in rows} == {"chr1"}
    assert len({row[7] for row in rows}) == len(rows)
    assert all(int(row[1]) < int(row[2]) for row in rows)
    assert min(int(row[9]) for row in rows) == 1
    sizes = [int(row[4]) - int(row[3]) + 1 for row in rows]
    assert all(3 <= size <= 8 for size in sizes)


def test_metadata_header_precedes_tsv_and_records_resolved_run(
    tmp_path: Path,
) -> None:
    path = tmp_path / "matrix.cool"
    counts = make_block_counts(12, [(0, 5), (6, 11)])
    write_cooler(path, {"chr1": counts})
    output_path = tmp_path / "out.tsv"
    argv = [
        str(path),
        "--no-balance",
        "--metadata",
        "header",
        "--min-size",
        "3",
        "--max-size",
        "8",
        "--minima-rank-radius",
        "2",
        "--minima-prominence",
        "1.0",
        "--max-neighbor-rank",
        "3",
        "-o",
        str(output_path),
    ]

    assert main(argv) == 0

    lines = output_path.read_text().splitlines()
    assert lines[0].startswith("# {")
    metadata = json.loads(lines[0][2:])
    assert metadata["generator"] == {"name": "grasstad", "version": __version__}
    assert metadata["command"] == {"program": "grasstad", "arguments": argv}
    assert metadata["parameters"] == {
        "input_path": str(path),
        "cooler_uri": str(path),
        "output_path": str(output_path),
        "mode": "tree",
        "resolution_bp": 10,
        "chromosomes": ["chr1"],
        "balanced": False,
        "weight_name": None,
        "band_width_bins": 16,
        "min_size_bins": 3,
        "max_size_bins": 8,
        "minima_rank_radius": 2,
        "minima_prominence_sd": 1.0,
        "overlap_cluster_radius_bins": 5,
        "overlap_orientation_threshold": 0.05,
        "max_neighbor_rank": 3,
        "penalty_zscore": 0.1,
        "noise_scale": 0.01,
    }
    rows = [line.split("\t") for line in lines[2:]]
    assert lines[1].split("\t") == list(HEADER)
    assert rows
    assert metadata["stats"] == {
        "chromosomes": 1,
        "bins": 12,
        "tads": len(rows),
        "tads_by_level": {
            str(level): sum(1 for row in rows if int(row[9]) == level)
            for level in sorted({int(row[9]) for row in rows})
        },
    }
    assert metadata["processing_seconds"] >= 0


def test_metadata_file_leaves_tsv_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(9, [(0, 3), (5, 8)])})
    output_path = tmp_path / "out.tsv"
    metadata_path = tmp_path / "run.json"

    assert (
        main(
            [
                str(path),
                "--no-balance",
                "--metadata",
                str(metadata_path),
                "-o",
                str(output_path),
            ]
        )
        == 0
    )

    lines = output_path.read_text().splitlines()
    assert lines[0].split("\t") == list(HEADER)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata_path.read_text(encoding="utf-8").startswith("{\n  ")
    assert metadata["parameters"]["output_path"] == str(output_path)
    assert metadata["stats"]["tads"] == len(lines) - 1


def test_explicit_metadata_none_matches_default_output(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(9, [(0, 3), (5, 8)])})
    default_output = tmp_path / "default.tsv"
    none_output = tmp_path / "none.tsv"

    assert main([str(path), "--no-balance", "-o", str(default_output)]) == 0
    assert (
        main(
            [
                str(path),
                "--no-balance",
                "--metadata",
                "none",
                "-o",
                str(none_output),
            ]
        )
        == 0
    )

    assert none_output.read_bytes() == default_output.read_bytes()


def test_metadata_path_conflicts_are_argument_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_path = tmp_path / "result.json"
    input_path = tmp_path / "input.json"
    missing_parent = tmp_path / "missing" / "run.json"
    directory_path = tmp_path / "directory.json"
    directory_path.mkdir()

    cases = [
        (
            [str(input_path), "-o", str(output_path), "--metadata", str(output_path)],
            "--metadata path must not be the output path",
        ),
        (
            [str(input_path), "--metadata", str(input_path)],
            "--metadata path must not be the input path",
        ),
        (
            [str(input_path), "--metadata", str(directory_path)],
            "--metadata path is a directory",
        ),
        (
            [str(input_path), "--metadata", str(missing_parent)],
            "--metadata parent directory does not exist",
        ),
    ]
    for argv, message in cases:
        with pytest.raises(SystemExit) as exc_info:
            main(argv)

        assert exc_info.value.code == 2
        assert message in capsys.readouterr().err


def test_metadata_file_not_written_when_tsv_write_fails(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(9, [(0, 3), (5, 8)])})
    metadata_path = tmp_path / "run.json"

    assert (
        main(
            [
                str(path),
                "--no-balance",
                "--metadata",
                str(metadata_path),
                "-o",
                str(tmp_path / "missing" / "out.tsv"),
            ]
        )
        == 1
    )

    assert not metadata_path.exists()


def test_metadata_write_failure_returns_error_after_tsv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(9, [(0, 3), (5, 8)])})
    output_path = tmp_path / "out.tsv"

    original_write_text = Path.write_text

    def fail_write(
        self: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        if self.name == "run.json":
            raise OSError("disk full")
        return original_write_text(
            self,
            data,
            encoding=encoding,
            errors=errors,
            newline=newline,
        )

    monkeypatch.setattr(Path, "write_text", fail_write)

    assert (
        main(
            [
                str(path),
                "--no-balance",
                "--metadata",
                str(tmp_path / "run.json"),
                "-o",
                str(output_path),
            ]
        )
        == 1
    )
    assert output_path.exists()
    assert "disk full" in capsys.readouterr().err


def test_metadata_header_reaches_stdout(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(9, [(0, 3), (5, 8)])})

    assert main([str(path), "--no-balance", "--metadata", "header"]) == 0

    stdout = capsys.readouterr().out
    lines = stdout.splitlines()
    assert lines[0].startswith("# {")
    assert lines[1].split("\t") == list(HEADER)
    assert json.loads(lines[0][2:])["parameters"]["chromosomes"] == ["chr1"]


@pytest.mark.parametrize("value", ["Header", "metadata", "output.txt"])
def test_invalid_metadata_target_is_an_argument_error(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["matrix.cool", "--metadata", value])

    assert exc_info.value.code == 2
    assert (
        "--metadata must be none, header, or a filename ending in .json" in capsys.readouterr().err
    )


def test_tree_mode_multiple_chromosomes_and_filter(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(
        path,
        {
            "chr1": make_block_counts(12, [(0, 5), (6, 11)]),
            "chr2": make_noisy_block_counts(9, [(0, 3), (5, 8)]),
        },
    )

    all_output = tmp_path / "all.tsv"
    assert (
        main(
            [
                str(path),
                "--no-balance",
                "--min-size",
                "3",
                "--max-size",
                "8",
                "--minima-rank-radius",
                "2",
                "--minima-prominence",
                "1.0",
                "-o",
                str(all_output),
            ]
        )
        == 0
    )
    rows = [line.split("\t") for line in all_output.read_text().splitlines()[1:]]
    assert {row[0] for row in rows} == {"chr1", "chr2"}
    assert len({row[7] for row in rows}) == len(rows)
    chromosomes = [row[0] for row in rows]
    assert chromosomes == sorted(chromosomes, key=["chr1", "chr2"].index)

    filtered_output = tmp_path / "chr2.tsv"
    assert (
        main(
            [
                str(path),
                "--chroms",
                "chr2",
                "--no-balance",
                "--min-size",
                "3",
                "--max-size",
                "8",
                "--minima-rank-radius",
                "2",
                "--minima-prominence",
                "1.0",
                "-o",
                str(filtered_output),
            ]
        )
        == 0
    )
    filtered_rows = [line.split("\t") for line in filtered_output.read_text().splitlines()[1:]]
    assert filtered_rows
    assert {row[0] for row in filtered_rows} == {"chr2"}


def test_overlap_mode_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    counts = make_block_counts(12, [(0, 5), (3, 9)])
    write_cooler(path, {"chr1": counts})
    output_path = tmp_path / "overlap.tsv"

    exit_code = main(
        [
            str(path),
            "--mode",
            "overlap",
            "--no-balance",
            "--min-size",
            "3",
            "--max-size",
            "10",
            "--minima-rank-radius",
            "2",
            "--minima-prominence",
            "1.0",
            "--penalty",
            "0.1",
            "-o",
            str(output_path),
        ]
    )

    assert exit_code == 0
    lines = output_path.read_text().splitlines()
    assert lines[0].split("\t") == list(HEADER)
    rows = [line.split("\t") for line in lines[1:]]
    assert rows
    assert all(row[8] == "NA" for row in rows)
    assert all(row[9] == "1" for row in rows)
    assert len({row[7] for row in rows}) == len(rows)
    sizes = [int(row[4]) - int(row[3]) + 1 for row in rows]
    assert all(3 <= size <= 10 for size in sizes)


def test_tree_and_overlap_modes_preserve_boundary_minima(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(12, [(0, 5), (6, 11)])})
    expected_minima = np.zeros((12, 8), dtype=bool)
    expected_minima[5, 0] = True
    calls: list[tuple[str, np.ndarray]] = []
    original_tree = build_candidate_pairs
    original_overlap = build_pairs_by_scale

    def fake_minima(
        scores: np.ndarray,
        minima_rank_radius: int,
        minima_prominence: float,
        informative: np.ndarray | None = None,
    ) -> np.ndarray:
        assert scores.shape == expected_minima.shape
        return expected_minima.copy()

    def capture_tree(
        minima: np.ndarray,
        n_bins: int,
        max_neighbor_rank: int = 5,
    ) -> set[tuple[int, int]]:
        calls.append(("tree", minima.copy()))
        return original_tree(minima, n_bins, max_neighbor_rank=max_neighbor_rank)

    def capture_overlap(
        minima: np.ndarray,
        n_bins: int,
        max_neighbor_rank: int = 5,
    ) -> list[set[tuple[int, int]]]:
        calls.append(("overlap", minima.copy()))
        return original_overlap(minima, n_bins, max_neighbor_rank=max_neighbor_rank)

    monkeypatch.setattr("grasstad.cli.find_scale_minima", fake_minima)
    monkeypatch.setattr("grasstad.cli.build_candidate_pairs", capture_tree)
    monkeypatch.setattr("grasstad.cli.build_pairs_by_scale", capture_overlap)

    for mode in ("tree", "overlap"):
        output_path = tmp_path / f"{mode}.tsv"
        assert (
            main(
                [
                    str(path),
                    "--mode",
                    mode,
                    "--no-balance",
                    "--min-size",
                    "3",
                    "--max-size",
                    "8",
                    "--minima-rank-radius",
                    "2",
                    "--minima-prominence",
                    "1.0",
                    "--penalty",
                    "0.1",
                    "-o",
                    str(output_path),
                ]
            )
            == 0
        )

    assert [mode for mode, _ in calls] == ["tree", "overlap"]
    for _, minima in calls:
        assert np.array_equal(minima, expected_minima)


def test_overlap_mode_uses_boundary_cluster_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(12, [(0, 5), (6, 11)])})
    orientation_calls: list[np.ndarray] = []
    cluster_calls: list[tuple[int, float, np.ndarray]] = []
    original_orientation = compute_boundary_orientation
    original_cluster = cluster_boundary_candidates

    def capture_orientation(
        frequency: BandedMatrix,
        minima: np.ndarray,
        informative: np.ndarray | None = None,
    ) -> np.ndarray:
        orientation_calls.append(minima.copy())
        return original_orientation(frequency, minima, informative=informative)

    def capture_cluster(
        scores: np.ndarray,
        minima: np.ndarray,
        orientation: np.ndarray,
        minima_rank_radius: int,
        radius: int,
        informative: np.ndarray | None = None,
        orientation_threshold: float = 0.05,
    ) -> dict[int, int]:
        cluster_calls.append((radius, orientation_threshold, minima.copy()))
        return original_cluster(
            scores,
            minima,
            orientation,
            minima_rank_radius,
            radius,
            informative=informative,
            orientation_threshold=orientation_threshold,
        )

    monkeypatch.setattr("grasstad.cli.compute_boundary_orientation", capture_orientation)
    monkeypatch.setattr("grasstad.cli.cluster_boundary_candidates", capture_cluster)

    def run_mode(mode: str) -> None:
        assert (
            main(
                [
                    str(path),
                    "--mode",
                    mode,
                    "--no-balance",
                    "--min-size",
                    "3",
                    "--max-size",
                    "8",
                    "--minima-rank-radius",
                    "2",
                    "--minima-prominence",
                    "1.0",
                    "--overlap-cluster-radius",
                    "4",
                    "--overlap-orientation-threshold",
                    "0.2",
                    "-o",
                    str(tmp_path / f"{mode}.tsv"),
                ]
            )
            == 0
        )

    run_mode("tree")
    assert orientation_calls == []
    assert cluster_calls == []

    run_mode("overlap")
    assert len(orientation_calls) == 1
    assert len(cluster_calls) == 1
    radius, threshold, minima = cluster_calls[0]
    assert radius == 4
    assert threshold == pytest.approx(0.2)
    assert minima.shape == (12, 8)
    assert np.array_equal(minima, orientation_calls[0])


def test_tree_and_overlap_modes_pass_max_neighbor_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(12, [(0, 5), (6, 11)])})
    calls: list[tuple[str, int]] = []
    original_tree = build_candidate_pairs
    original_overlap = build_pairs_by_scale

    def capture_tree(
        minima: np.ndarray,
        n_bins: int,
        max_neighbor_rank: int = 5,
    ) -> set[tuple[int, int]]:
        calls.append(("tree", max_neighbor_rank))
        return original_tree(
            minima,
            n_bins,
            max_neighbor_rank=max_neighbor_rank,
        )

    def capture_overlap(
        minima: np.ndarray,
        n_bins: int,
        max_neighbor_rank: int = 5,
    ) -> list[set[tuple[int, int]]]:
        calls.append(("overlap", max_neighbor_rank))
        return original_overlap(
            minima,
            n_bins,
            max_neighbor_rank=max_neighbor_rank,
        )

    monkeypatch.setattr("grasstad.cli.build_candidate_pairs", capture_tree)
    monkeypatch.setattr("grasstad.cli.build_pairs_by_scale", capture_overlap)

    for mode in ("tree", "overlap"):
        output_path = tmp_path / f"{mode}.tsv"
        assert (
            main(
                [
                    str(path),
                    "--mode",
                    mode,
                    "--no-balance",
                    "--min-size",
                    "3",
                    "--max-size",
                    "8",
                    "--minima-rank-radius",
                    "2",
                    "--minima-prominence",
                    "1.0",
                    "--max-neighbor-rank",
                    "3",
                    "-o",
                    str(output_path),
                ]
            )
            == 0
        )

    assert calls == [("tree", 3), ("overlap", 3)]


def test_isolated_zero_bin_is_not_a_boundary_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "matrix.cool"
    counts = make_block_counts(12, [(0, 5), (6, 11)])
    counts[3, :] = 0
    counts[:, 3] = 0
    write_cooler(path, {"chr1": counts})

    informative_masks: list[np.ndarray | None] = []
    boundary_masks: list[np.ndarray | None] = []
    original_minima = find_scale_minima
    original_scores = compute_boundary_scores

    def capture_mask(
        scores: np.ndarray,
        minima_rank_radius: int,
        minima_prominence: float,
        informative: np.ndarray | None = None,
    ) -> np.ndarray:
        informative_masks.append(None if informative is None else informative.copy())
        return original_minima(
            scores,
            minima_rank_radius,
            minima_prominence,
            informative=informative,
        )

    def capture_boundary_mask(
        frequency: BandedMatrix,
        max_size: int,
        informative: np.ndarray | None = None,
    ) -> np.ndarray:
        boundary_masks.append(None if informative is None else informative.copy())
        return original_scores(frequency, max_size, informative=informative)

    monkeypatch.setattr("grasstad.cli.find_scale_minima", capture_mask)
    monkeypatch.setattr("grasstad.cli.compute_boundary_scores", capture_boundary_mask)

    for mode in ("tree", "overlap"):
        output_path = tmp_path / f"{mode}.tsv"
        assert (
            main(
                [
                    str(path),
                    "--mode",
                    mode,
                    "--no-balance",
                    "--min-size",
                    "3",
                    "--max-size",
                    "8",
                    "--minima-rank-radius",
                    "2",
                    "--minima-prominence",
                    "1.0",
                    "--penalty",
                    "0.1",
                    "-o",
                    str(output_path),
                ]
            )
            == 0
        )
        lines = output_path.read_text().splitlines()
        for line in lines[1:]:
            row = line.split("\t")
            assert int(row[3]) != 3
            assert int(row[4]) != 3

    assert len(informative_masks) == 2
    assert len(boundary_masks) == 2
    for mask in informative_masks + boundary_masks:
        assert mask is not None
        assert mask.shape == (12,)
        assert not mask[3]
        assert int(mask.sum()) == 11


def test_cli_error_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(8, [(0, 3)])})

    with pytest.raises(SystemExit):
        main([str(path), "--min-size", "5", "--max-size", "3"])
    for options in (
        ["--overlap-cluster-radius", "-1"],
        ["--overlap-orientation-threshold", "1.5"],
    ):
        with pytest.raises(SystemExit):
            main([str(path), *options])

    assert main([str(path), "--chroms", "chrX", "--no-balance"]) == 1
    stderr = capsys.readouterr().err
    assert "unknown chromosome" in stderr


def _run_script(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def test_entry_exits_by_sigint() -> None:
    script = """
import grasstad.cli as cli

def interrupt(*_args, **_kwargs):
    raise KeyboardInterrupt

cli.load_cooler = interrupt
raise SystemExit(cli.entry(["matrix.cool", "--no-balance"]))
"""
    result = _run_script(script)

    assert result.returncode == -signal.SIGINT


def test_entry_runs_cleanup_before_sigint_death(tmp_path: Path) -> None:
    marker = tmp_path / "cleaned.txt"
    script = f"""
from contextlib import contextmanager
from pathlib import Path
import grasstad.cli as cli

@contextmanager
def resource():
    try:
        yield
    finally:
        Path({str(marker)!r}).write_text("cleaned")

def interrupt(*_args, **_kwargs):
    with resource():
        raise KeyboardInterrupt

cli.load_cooler = interrupt
raise SystemExit(cli.entry(["matrix.cool", "--no-balance"]))
"""
    result = _run_script(script)

    assert result.returncode == -signal.SIGINT
    assert marker.read_text() == "cleaned"


def test_main_propagates_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("grasstad.cli.load_cooler", interrupt)

    with pytest.raises(KeyboardInterrupt):
        main(["matrix.cool", "--no-balance"])


def test_main_leaves_sigint_handler_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(8, [(0, 3)])})
    handler = signal.getsignal(signal.SIGINT)

    assert main([str(path), "--no-balance"]) == 0
    assert signal.getsignal(signal.SIGINT) is handler

    assert main([str(tmp_path / "missing.cool"), "--no-balance"]) == 1
    assert signal.getsignal(signal.SIGINT) is handler


def test_console_script_uses_entry_wrapper() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())

    assert data["project"]["scripts"]["grasstad"] == "grasstad.cli:entry"


def test_cli_logs_stages_and_emitted_tad_count(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(12, [(0, 5), (6, 11)])})
    output_path = tmp_path / "out.tsv"

    with caplog.at_level(logging.INFO):
        exit_code = main(
            [
                str(path),
                "--no-balance",
                "--min-size",
                "3",
                "--max-size",
                "8",
                "--minima-rank-radius",
                "2",
                "--minima-prominence",
                "1.0",
                "-o",
                str(output_path),
            ]
        )

    assert exit_code == 0
    rows = output_path.read_text().splitlines()[1:]
    messages = [record.getMessage() for record in caplog.records]
    emitted = [message for message in messages if message.startswith("Emitted ")]
    assert emitted == [f"Emitted {len(rows)} TADs"]
    assert any("Loading contact matrix" in message for message in messages)
    assert any("Calling TADs in tree mode" in message for message in messages)
    assert any("Calling TADs in tree mode" in message for message in messages)
    assert any("Writing TADs" in message for message in messages)


def test_log_format_matches_timestamp_layout() -> None:
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    record = logging.LogRecord(
        name="grasstad",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="stage message",
        args=(),
        exc_info=None,
    )

    line = formatter.format(record)

    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - INFO - stage message", line)


def test_cli_logs_go_to_stderr_not_stdout(tmp_path: Path) -> None:
    path = tmp_path / "matrix.cool"
    write_cooler(path, {"chr1": make_block_counts(12, [(0, 5), (6, 11)])})

    result = subprocess.run(
        [sys.executable, "-m", "grasstad", str(path), "--no-balance", "-o", "-"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    stdout_lines = result.stdout.splitlines()
    assert stdout_lines[0].split("\t") == list(HEADER)
    assert " - INFO - " not in result.stdout
    assert any(
        re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - INFO - ", line)
        for line in result.stderr.splitlines()
    )
