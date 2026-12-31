"""cli._print_answers: `ask` prints option names and level descriptions as the caller wrote them."""

from __future__ import annotations

import pytest

from strands_decider import cli
from strands_decider.schema import ChoiceAnswer, ScoreAnswer, SystemOneResponse, Usage

# As markup, rich drops the first two, fails on the third, makes the fourth an emoji and reads the
# fifth as escaping the tag after it.
NAMES = ["[bug]", "list[int]", "[/INST]", ":bug:", "back\\", "plain"]


def _printed(capsys, answer) -> list[str]:
    cli._print_answers(SystemOneResponse(model="m", answers={"q": answer}, usage=Usage()))
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("name", NAMES)
def test_a_choice_prints_its_options_as_written(capsys, name):
    headline, *rows = _printed(
        capsys,
        ChoiceAnswer(choice=name, probabilities={name: 0.75, "other": 0.25}, confidence=0.5),
    )
    assert headline == f"q -> {name} (confidence 0.500)"
    assert rows == [f"    {name:<24} 0.750", f"    {'other':<24} 0.250"]


@pytest.mark.parametrize("name", NAMES)
def test_a_score_prints_its_levels_as_written(capsys, name):
    _, *rows = _printed(
        capsys,
        ScoreAnswer(
            score=0.25,
            legend={"0": name, "1": "high"},
            probabilities={"0": 0.75, "1": 0.25},
            confidence=0.5,
        ),
    )
    assert rows == [f"    0: {name:<40} 0.750", f"    1: {'high':<40} 0.250"]
