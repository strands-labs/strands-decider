"""The `strands_decider.vllm` subpackage must stay quarantined.

Importing `strands_decider` on a machine without vLLM must not drag in `strands_decider.vllm`,
whose `register()` monkey-patches vLLM's `EngineCore`. The quarantine is what makes the vLLM
feature cost-free for library consumers who did not install the `[vllm]` extra.
"""

from __future__ import annotations

import subprocess
import sys


def test_strands_decider_import_does_not_pull_vllm_subpackage() -> None:
    script = (
        "import sys; import strands_decider; "
        "assert 'strands_decider.vllm' not in sys.modules, "
        "'strands_decider imported its vllm subpackage: the monkey-patches would leak'"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
