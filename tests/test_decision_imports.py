"""The decision engine and the llama.cpp backend must import without torch, transformers or the Hub
client: the Lambda function runs them in an image that has none of them. Run in a fresh
interpreter, so modules other tests imported do not count."""

from __future__ import annotations

import subprocess
import sys


def test_the_decision_engine_and_the_llama_cpp_backend_import_without_torch():
    code = (
        "import sys, strands_decider.decision, strands_decider.backends.llama_cpp; "
        "assert not {'torch', 'transformers', 'huggingface_hub'} & set(sys.modules), "
        "sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
