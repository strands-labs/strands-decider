"""`ask` reports a bad --choice, --score or --image as a usage error, before it loads a model."""

from __future__ import annotations

import pytest
import typer
from typer.testing import CliRunner

from strands_decider import cli


def _ask(*args: str):
    return ["ask", "no-such-checkpoint", "--state", "s", *args]


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (("--choice", "team?=billing"), "choice requires at least 2 options"),
        (("--choice", "team?=billing,billing"), "choice requires at least 2 options"),
        (("--score", "urgency?=low"), "score requires between 2 and 10 levels"),
        (("--score", "urgency?=" + "a," * 11), "score requires between 2 and 10 levels"),
        (("--noul", "urgent?", "--image", "missing.png"), "'missing.png' does not exist"),
        (("--noul", "urgent?", "--image", "."), "'.' is a directory"),
    ],
)
def test_a_bad_argument_is_a_usage_error(args, reason):
    result = CliRunner().invoke(cli.app, _ask(*args), standalone_mode=False)
    assert isinstance(result.exception, typer.BadParameter)
    assert reason in result.exception.message
    assert "Value error" not in result.exception.message  # pydantic's wording


def test_a_usage_error_exits_with_2():
    assert CliRunner().invoke(cli.app, _ask("--choice", "team?=billing")).exit_code == 2
