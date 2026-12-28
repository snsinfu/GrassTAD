from __future__ import annotations

import pytest

from grasstad.cli import build_parser, main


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
    assert arguments.output == "-"
