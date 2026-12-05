"""Gemma's GELU (tanh approximation) for the NKI Library's shard-on-I blockwise MoE kernels.

nkilib's `compute_intermediate_states` (core/moe/moe_cte/moe_cte_utils.py), which computes
act(gate) * up for the shard-on-I kernels, has branches for SiLU, Swish and SquaredReLU only: with
ActFnType.GELU_Tanh_Approx it never writes its output tile, so the kernel returns garbage (zeros and
NaN rows). `install()` writes a copy of that function with a GELU_Tanh_Approx branch
(nl.gelu_apprx_tanh(gate) * up) to a module file and points bwmm_shard_on_I at it.
"""

from __future__ import annotations

import importlib.util
import inspect
import os
import tempfile

_ANCHOR = """            elif activation_function == ActFnType.Swish:
                nisa.activation(
                    op=nl.gelu_apprx_sigmoid,
                    data=gate_and_up_proj_states[0]"""

_BRANCH = """            elif activation_function == ActFnType.GELU_Tanh_Approx:
                nisa.activation(
                    op=nl.gelu_apprx_tanh,
                    data=gate_and_up_proj_states[0][b_psum_idx][i_tile_idx][0:num_tile, 0:free_size],
                    scale=1.0,
                    dst=tmp_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                )
                nisa.tensor_tensor(
                    dst=intermediate_states_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                    data1=tmp_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                    data2=gate_and_up_proj_states[1][b_psum_idx][i_tile_idx][0:num_tile, 0:free_size],
                    op=nl.multiply,
                )

"""


def install() -> None:
    from nkilib.core.moe.moe_cte import bwmm_shard_on_I, moe_cte_utils

    fn = moe_cte_utils.compute_intermediate_states
    if getattr(bwmm_shard_on_I.compute_intermediate_states, "gelu_tanh_patch", False):
        return
    src = inspect.getsource(fn)
    if "GELU_Tanh_Approx" in src:  # fixed upstream
        return
    if src.count(_ANCHOR) != 1:
        raise RuntimeError("nkilib compute_intermediate_states changed; review the GELU patch")
    src = src.replace(_ANCHOR, _BRANCH + _ANCHOR)
    header = "from nkilib.core.moe.moe_cte.moe_cte_utils import *  # noqa: F403\n" + "".join(
        f"from nkilib.core.moe.moe_cte.moe_cte_utils import {n}\n"
        for n in sorted(set(fn.__code__.co_names) & set(vars(moe_cte_utils)))
    )
    d = tempfile.mkdtemp(prefix="nki_moe_gelu_")
    path = os.path.join(d, "nki_moe_gelu_patched.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n\n" + src)
    spec = importlib.util.spec_from_file_location("nki_moe_gelu_patched", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    patched = mod.compute_intermediate_states
    patched.gelu_tanh_patch = True
    bwmm_shard_on_I.compute_intermediate_states = patched
