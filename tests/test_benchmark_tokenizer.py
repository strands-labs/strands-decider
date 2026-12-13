import pytest

from benchmark.runner.config import tokenizer_id

MODEL = "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610"


@pytest.mark.parametrize(
    "checkpoint",
    [
        # What the EKS and SageMaker containers report: a path on the server, not on the client.
        "/opt/ml/model/strands-decider-2B-qwen3.5-v1-2610",
        "./checkpoints/v19/",
        None,
        "",
    ],
)
def test_falls_back_to_the_model_when_the_checkpoint_cannot_load_here(checkpoint):
    assert tokenizer_id(checkpoint, MODEL) == MODEL


def test_a_hub_id_from_health_wins():
    assert tokenizer_id("StrandsAgents/strands-decider-E2B-gemma4-v2-2611", MODEL) == (
        "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
    )


def test_a_local_checkpoint_that_exists_here_wins(tmp_path):
    assert tokenizer_id(str(tmp_path), MODEL) == str(tmp_path)
