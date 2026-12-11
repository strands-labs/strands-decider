"""The `strands_decider.vllm` subpackage must stay quarantined.

Importing `strands_decider` on a machine without vLLM must not drag in `strands_decider.vllm`,
whose `register()` monkey-patches vLLM's `EngineCore`. The quarantine is what makes the vLLM
feature cost-free for library consumers who did not install the `[vllm]` extra.

The entry point is declared on the base distribution, so a user with vLLM installed for an
unrelated workload would otherwise have vLLM auto-discover and run `register()`. We defend
against that with a runtime opt-in (`STRANDS_DECIDER_VLLM_PLUGIN=1`); the second test asserts
`register()` is a no-op without it.
"""

from __future__ import annotations

import os
import subprocess
import sys


def test_strands_decider_import_does_not_pull_vllm_subpackage() -> None:
    script = (
        "import sys; import strands_decider; "
        "assert 'strands_decider.vllm' not in sys.modules, "
        "'strands_decider imported its vllm subpackage: the monkey-patches would leak'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_register_is_noop_without_opt_in() -> None:
    """Without the opt-in env var, `register()` must not import or patch vLLM."""
    env = {k: v for k, v in os.environ.items() if k != "STRANDS_DECIDER_VLLM_PLUGIN"}
    script = (
        "import sys; "
        "import strands_decider.vllm as plugin; "
        "plugin.register(); "
        "assert 'vllm' not in sys.modules, "
        "'register() imported vllm without opt-in: the monkey-patches would leak'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr
