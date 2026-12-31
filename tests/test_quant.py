"""strands_decider.quant: the CPTC code, the Hadamard transform, adaptive rounding, the quantized
layers and installing them into a torso, and the quantization benchmark's scoring. CPU only."""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import shlex
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
import torch.nn.functional as F
from hub_support import COMMIT, local_hub
from safetensors.torch import save_file

from strands_decider.quant import cptc, hadamard, rounding, runtime


@pytest.fixture(scope="module")
def code() -> cptc.Code:
    c, _ = cptc.generate_table(8, 4, samples=1 << 14, rounds=2, damped=1)
    return c


def _quantizer(code: cptc.Code):
    states = code.states()

    def q(tiles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        words = cptc.pack(cptc.encode(tiles, code, states=states), code.bits)
        return words, cptc.decode(words, code)

    return q


# ---------------------------------------------------------------- the code


def test_table6_pairs_read_their_depth():
    for depth in range(7, 17):
        for bits in range(1, 7):
            assert cptc.depth_of(*cptc.coefficients(depth, bits)) <= depth
        # The unified pair and the K=4 pair read the whole window of their depth.
        assert cptc.depth_of(*cptc.coefficients(depth, 4)) == depth


def test_pack_puts_each_code_at_the_bottom_of_its_window():
    for bits in (2, 3, 4):
        codes = torch.randint(0, 1 << bits, (5, cptc.BLOCK), dtype=torch.uint8)
        words = cptc.pack(codes, bits)
        assert words.shape[1] * 32 == codes.shape[1] * bits
        got = cptc.windows(words, bits) & ((1 << bits) - 1)
        assert torch.equal(got, codes.long())


def test_decode_is_algorithm_one_per_value(code):
    words = torch.randint(-(1 << 31), (1 << 31) - 1, (3, 32), dtype=torch.int32)
    vals = cptc.decode(words, code)
    q = cptc.windows(words, code.bits)
    for b, t in itertools.product(range(3), range(0, 256, 17)):
        x = int(q[b, t])
        i = ((x * code.a0) % 65536 >> 10) + ((x * code.a1) % 65536 >> 10)
        assert float(vals[b, t]) == float(code.table[i])


def test_viterbi_finds_the_cheapest_walk():
    """Against every bit stream of a small trellis (L=6, K=2, four values)."""
    depth, bits, t = 6, 2, 4
    table = torch.linspace(-1.5, 1.5, cptc.TABLE_SIZE)
    a0, a1 = cptc.coefficients(depth, bits)
    states = cptc.state_values(depth, a0, a1, table)
    w = torch.randn(1, t, generator=torch.Generator().manual_seed(3))
    path = cptc._viterbi(w, states, depth, bits, None)
    got = float(((w - states[path]) ** 2).sum())
    mask = (1 << depth) - 1
    best = math.inf
    for stream in range(1 << (depth + (t - 1) * bits)):
        s = [(stream >> (i * bits)) & mask for i in range(t)]
        best = min(best, float(((w[0] - states[s]) ** 2).sum()))
    assert got == pytest.approx(best, rel=1e-6)
    # Consecutive states share L - K bits.
    assert all(
        int(path[0, i - 1]) >> bits == int(path[0, i]) & ((1 << (depth - bits)) - 1)
        for i in range(1, t)
    )


def test_tail_biting_costs_little_over_the_open_walk(code):
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(5))
    _, rec = cptc.quantize(w, code)
    open_walk = cptc._viterbi(w, code.states(), code.depth, code.bits, None)
    open_mse = float(((w - code.states()[open_walk]) ** 2).mean())
    mse = float(((w - rec) ** 2).mean())
    assert open_mse <= mse <= open_mse * 1.05
    assert cptc.effective_bits(mse) > 3.5  # the paper's L=8, K=4 is 3.77


def test_code_round_trips_through_its_dict(code):
    again = cptc.Code.from_dict(json.loads(json.dumps(code.to_dict())))
    assert (again.bits, again.depth, again.a0, again.a1) == (
        code.bits,
        code.depth,
        code.a0,
        code.a1,
    )
    assert torch.equal(again.table, code.table)


# ---------------------------------------------------------------- Hadamard


@pytest.mark.parametrize("n", [16, 12, 20, 48, 80, 160])
def test_hadamard_is_orthonormal(n):
    h = hadamard.matrix(n)
    assert torch.allclose(h @ h.T, torch.eye(n, dtype=h.dtype), atol=1e-12)


def test_rotation_inverts_and_rotates_the_hessian():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(32, 48, dtype=torch.float64)
    s_out, s_in = hadamard.signs(32, g).double(), hadamard.signs(48, g).double()
    r = hadamard.rotate(w, s_out, s_in)
    assert torch.allclose(hadamard.unrotate(r, s_out, s_in), w, atol=1e-12)
    u = hadamard.matrix(32) @ torch.diag(s_out)
    v = hadamard.matrix(48) @ torch.diag(s_in)
    assert torch.allclose(r, u @ w @ v.T, atol=1e-12)
    a = torch.randn(48, 48, dtype=torch.float64)
    h = a @ a.T
    assert torch.allclose(hadamard.rotate_hessian(h, s_in), v @ h @ v.T, atol=1e-10)


# ---------------------------------------------------------------- rounding


def _spd(k: int, rank: int, seed: int) -> torch.Tensor:
    a = torch.randn(k, rank, generator=torch.Generator().manual_seed(seed))
    return a @ a.T + 0.05 * torch.eye(k)


def test_hessian_rounding_beats_nearest_on_its_loss(code):
    w = torch.randn(32, 48, generator=torch.Generator().manual_seed(1))
    h_in, h_out = _spd(48, 6, 2), _spd(32, 4, 3)
    q = _quantizer(code)
    loss = {}
    for name, (a, b) in {
        "nearest": (None, None),
        "ldlq": (h_in, None),
        "yaqa": (h_in, h_out),
    }.items():
        _, hat = rounding.two_sided(w, q, a, b)
        loss[name] = rounding.proxy_loss(w - hat, h_in, h_out)
    assert loss["yaqa"] < loss["ldlq"] < loss["nearest"]


def test_round_many_equals_one_at_a_time(code):
    q = _quantizer(code)
    w1 = torch.randn(32, 48, generator=torch.Generator().manual_seed(4))
    w2 = torch.randn(16, 32, generator=torch.Generator().manual_seed(5))
    hs = [(_spd(48, 5, 6), _spd(32, 3, 7)), (_spd(32, 5, 8), _spd(16, 3, 9))]
    r = [rounding.Rounding(w, a, b) for w, (a, b) in zip((w1, w2), hs, strict=True)]
    rounding.round_many(r, q)
    for ri, w, (a, b) in zip(r, (w1, w2), hs, strict=True):
        payload, hat = rounding.two_sided(w, q, a, b)
        assert torch.equal(ri.hat, hat)
        assert torch.equal(ri.payload, payload)


@pytest.mark.parametrize("n", [1, 16, 20, 48, 256, 1024, 2560, 4096, 10240])
def test_products_are_the_hadamard_transform(n):
    x = torch.randn(2, 3, n, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    for transpose in (False, True):
        want = hadamard.hadamard(x, transpose)
        assert torch.allclose(hadamard.products(x, transpose), want, atol=1e-10)
    # Made while serving, the kept factors must also do for a call that records gradients.
    hadamard._factors.cache_clear()
    with torch.inference_mode():
        hadamard.products(x)
    y = x.clone().requires_grad_()
    hadamard.products(y).sum().backward()
    assert y.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_fused_decode_has_the_same_bits(code):
    c3, _ = cptc.generate_table(8, 3, samples=1 << 14, rounds=2, damped=1)
    for c, m, n in ((code, 32, 64), (c3, 32, 64), (code, 48, 32), (c3, 256, 512)):
        words = torch.randint(-(2**31), 2**31, (m * n // 256, 8 * c.bits), dtype=torch.int32)
        for scale in (0.3, 1.7):
            layer = runtime.CPTCLinear(words, torch.ones(n), torch.ones(m), scale, c)
            plain = layer._rotated(words, torch.bfloat16)
            assert torch.equal(layer.cuda()._rotated(words.cuda(), torch.bfloat16).cpu(), plain)


def test_gptq_beats_round_to_nearest_groups():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(32, 64, generator=g)
    x = torch.randn(256, 64, generator=g) @ torch.randn(64, 64, generator=g)
    h = x.T @ x
    codes, scales, zeros, hat = rounding.gptq(w, h, bits=4, group=32, block=32)
    assert int(codes.max()) <= 15
    deq = ((codes.float().view(32, 2, 32) - zeros[..., None]) * scales[..., None]).view(32, 64)
    assert torch.allclose(deq, hat, atol=1e-5)
    rtn = []
    for k in range(0, 64, 32):
        grp = w[:, k : k + 32]
        lo, hi = grp.min(1).values.clamp(max=0), grp.max(1).values.clamp(min=0)
        s = ((hi - lo) / 15).clamp_min(1e-12)[:, None]
        z = torch.round(-lo[:, None] / s)
        rtn.append(s * (torch.clamp(torch.round(grp / s) + z, 0, 15) - z))
    rtn_hat = torch.cat(rtn, 1)
    assert rounding.proxy_loss(w - hat, h, None) < rounding.proxy_loss(w - rtn_hat, h, None)


# ---------------------------------------------------------------- the quantized layers


def _cptc_layer(code: cptc.Code, m: int, n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(m, n, generator=g) * 0.05
    s_in, s_out = hadamard.signs(n, g), hadamard.signs(m, g)
    wr = hadamard.rotate(w, s_out, s_in)
    scale = float(wr.square().mean().sqrt() / code.table.square().mean().sqrt())
    payload, hat = rounding.two_sided(wr / scale, _quantizer(code), None, None)
    words = payload.reshape(-1, payload.shape[-1])
    expected = hadamard.unrotate(hat * scale, s_out, s_in)
    return words, s_in, s_out, scale, expected


def test_cptc_linear_computes_the_decoded_weight(code):
    words, s_in, s_out, scale, expected = _cptc_layer(code, 32, 48, 0)
    x = torch.randn(3, 5, 48)
    want = F.linear(x, expected)
    for mode in runtime.MODES:
        lin = runtime.CPTCLinear(words, s_in, s_out, scale, code, mode=mode, dtype=torch.float32)
        assert torch.allclose(lin(x), want, atol=1e-5), mode
    deq = runtime.CPTCLinear(
        words, s_in, s_out, scale, code, mode="dequantized", dtype=torch.float32
    )
    assert torch.allclose(deq.weight, expected, atol=1e-6)
    # per-forward keeps K bits per weight, not the weight
    per = runtime.CPTCLinear(words, s_in, s_out, scale, code, dtype=torch.float32)
    assert per.weight is None and per.words.numel() * 32 == 32 * 48 * code.bits


@pytest.mark.parametrize(("m", "n"), [(64, 64), (80, 80), (48, 80)])
def test_the_rotations_run_in_float32_under_autocast(code, monkeypatch, m, n):
    """An input whose rotation overflows float16 before its division by sqrt(n), and whose output
    does not: the layer answers as it does without autocast, and its linear still runs in float16."""
    flat = cptc.Code(code.bits, code.depth, code.a0, code.a1, torch.full_like(code.table, 0.01))
    words = torch.zeros(m * n // 256, 8 * code.bits, dtype=torch.int32)
    ran, linear = [], F.linear

    def spy(*args):
        ran.append(linear(*args))
        return ran[-1]

    monkeypatch.setattr(runtime.F, "linear", spy)
    x = torch.full((1, n), 1500.0)
    for mode in runtime.MODES:
        layers, outs = [], []
        for autocast in (False, True):
            with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
                layers.append(
                    runtime.CPTCLinear(
                        words, torch.ones(n), torch.ones(m), 1.0, flat, mode=mode, dtype=x.dtype
                    )
                )
                outs.append(layers[-1](x))
            assert ran[-1].dtype == (torch.float16 if autocast else torch.float32), mode
        assert torch.allclose(outs[1].float(), outs[0], rtol=2e-3, atol=2.0), mode
        if mode == "dequantized":  # decoded while autocast was on
            assert torch.equal(layers[1].weight, layers[0].weight)
    big = torch.full((2, n), 1500.0)
    for transform in (hadamard.hadamard, hadamard.products):
        for transpose in (False, True):
            want = transform(big, transpose)
            with torch.autocast("cpu", dtype=torch.float16):
                got = transform(big, transpose)
            assert got.dtype == torch.float32 and torch.equal(got, want)


@pytest.mark.parametrize("fill", [0.0, float("nan"), float("inf")])
def test_gptq_refuses_a_hessian_without_statistics(fill):
    w, h = torch.randn(16, 64), torch.full((64, 64), fill)
    with pytest.raises(ValueError, match="no inputs were collected"):
        rounding.gptq(w, h, group=32, block=32)
    one_input = torch.zeros(64, 64)
    one_input[0, 0] = 1.0  # the others are dead: a real activation pattern
    assert rounding.gptq(w, one_input, group=32, block=32)[3][:, 0].abs().sum() > 0


def test_a_table_needs_samples():
    with pytest.raises(ValueError, match="at least one block"):
        cptc.generate_table(8, 4, samples=cptc.BLOCK - 1)


def test_int_group_linear_computes_the_gptq_weight():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 64, generator=g)
    codes, scales, zeros, hat = rounding.gptq(w, torch.eye(64), bits=4, group=32, block=32)
    packed = runtime.pack_nibbles(codes)
    x = torch.randn(4, 64)
    for mode in runtime.MODES:
        lin = runtime.IntGroupLinear(
            packed, scales, zeros, bits=4, group=32, mode=mode, dtype=torch.float32
        )
        assert torch.allclose(lin(x), F.linear(x, hat), atol=1e-4), mode


def test_apply_installs_the_quantized_decoder_layers(code, tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    torch.manual_seed(0)
    cfg = transformers.Gemma4TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        hidden_size_per_layer_input=16,
        vocab_size_per_layer_input=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        num_kv_shared_layers=0,
        tie_word_embeddings=True,
        pad_token_id=0,
    )
    lm = transformers.Gemma4ForCausalLM(cfg).eval()
    torso = lm.model
    linears = runtime.decoder_linears(torso)
    assert linears and all(n.startswith("layers.") for n in linears)
    assert not any("embed" in n or "norm" in n for n in linears)
    tensors, expected = {}, {}
    for i, (name, lin) in enumerate(linears.items()):
        m, n = lin.weight.shape
        words, s_in, s_out, scale, want = _cptc_layer(code, m, n, i)
        tensors |= {
            f"{name}.words": words,
            f"{name}.s_in": s_in.to(torch.int8),
            f"{name}.s_out": s_out.to(torch.int8),
            f"{name}.scale": torch.tensor(scale),
        }
        expected[name] = want
    os.makedirs(tmp_path / "quant")
    save_file(tensors, tmp_path / "quant" / "weights.safetensors")
    config = {
        "format": "cptc",
        "layers": list(linears),
        "code_of": dict.fromkeys(linears, "4"),
        "codes": {"4": code.to_dict()},
    }
    (tmp_path / "quant" / "quant.json").write_text(json.dumps(config))
    assert runtime.is_quantized(str(tmp_path))

    ids = torch.randint(1, 128, (1, 6))
    outs = {}
    for mode in runtime.MODES:
        t = transformers.Gemma4ForCausalLM(cfg).eval().model
        t.load_state_dict(torso.state_dict())
        embed = t.embed_tokens.weight.clone()
        runtime.apply(t, str(tmp_path), mode=mode)
        assert torch.equal(t.embed_tokens.weight, embed)  # embeddings untouched
        for name in linears:
            mod = t.get_submodule(name)
            assert isinstance(mod, runtime.CPTCLinear) and mod.mode == mode
        with torch.no_grad():
            outs[mode] = t(input_ids=ids).last_hidden_state
    ref = transformers.Gemma4ForCausalLM(cfg).eval().model
    ref.load_state_dict(torso.state_dict())
    with torch.no_grad():
        for name, w in expected.items():
            ref.get_submodule(name).weight.copy_(w)
        want = ref(input_ids=ids).last_hidden_state
    for mode, got in outs.items():
        assert torch.allclose(got, want, atol=1e-4), mode


def test_a_quant_folder_without_its_config_is_not_an_unquantized_checkpoint(tmp_path):
    assert not runtime.is_quantized(str(tmp_path))
    (tmp_path / "quant").mkdir()
    assert runtime.is_quantized(str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"quant\.json"):
        runtime.apply(torch.nn.Module(), str(tmp_path))


PLAIN = ["config.json", "model.safetensors"]
WHOLE = [*PLAIN, "quant/quant.json", "quant/weights.safetensors"]
PARTIAL = [*PLAIN, "quant/weights.safetensors"]


def _hub(monkeypatch, listed=None, cached=None):
    """A Hub, and a cache, that list these files (None: they cannot); returns what they are asked."""
    asked = []

    def list_repo_files(self, repo, *, revision=None):
        asked.append(("hub", repo, revision))
        if listed is None:
            raise ConnectionError("no network")
        return listed

    def cached_tree(repo, *, revision=None, cache_dir=None):
        asked.append(("cache", repo, revision))
        if cached is None:
            raise LookupError("never downloaded")
        return [SimpleNamespace(path=name) for name in cached]

    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", list_repo_files)
    monkeypatch.setattr(huggingface_hub, "get_cached_repo_tree", cached_tree)
    return asked


@pytest.mark.parametrize("files", [WHOLE, PARTIAL])
def test_an_unread_quant_folder_is_refused_on_the_hub(files, monkeypatch):
    asked = _hub(monkeypatch, listed=files)
    with pytest.raises(ValueError, match="org/m has a quant/ folder"):
        runtime.refuse_unread("org/m", "vLLM", "v2")
    assert asked == [("hub", "org/m", "v2")]
    _hub(monkeypatch, cached=files)  # offline
    with pytest.raises(ValueError, match="org/m has a quant/ folder"):
        runtime.refuse_unread("org/m", "vLLM", "v2")


def test_an_ordinary_hub_repo_is_admitted_by_its_file_list(monkeypatch):
    asked = _hub(monkeypatch, listed=PLAIN)
    runtime.refuse_unread("org/m", "vLLM")
    assert asked == [("hub", "org/m", None)]
    asked = _hub(monkeypatch, cached=PLAIN)
    runtime.refuse_unread("org/m", "vLLM")
    assert asked == [("hub", "org/m", None), ("cache", "org/m", None)]

    class Resolved(str):  # as huggingface_hub.ResolvedRevision, which vLLM passes
        resolved = COMMIT

    asked = _hub(monkeypatch, listed=PLAIN)
    runtime.refuse_unread("org/m", "vLLM", Resolved("main"))
    assert asked == [("cache", "org/m", COMMIT), ("hub", "org/m", COMMIT)]


def test_a_hub_repo_that_cannot_be_listed_is_refused(monkeypatch):
    _hub(monkeypatch)
    with pytest.raises(
        ValueError, match=r"cannot tell whether .*`hf download org/m --revision v2`"
    ):
        runtime.refuse_unread("org/m", "vLLM", "v2")


def test_a_cache_snapshot_without_the_folder_is_judged_by_the_repos_files(tmp_path, monkeypatch):
    """vLLM offline passes the snapshot's path, and the snapshot may be a partial download."""
    snapshot = tmp_path / "models--org--m" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    for files in (WHOLE, PARTIAL):
        asked = _hub(monkeypatch, cached=files)
        with pytest.raises(ValueError, match="has a quant/ folder"):
            runtime.refuse_unread(str(snapshot), "vLLM")
        assert asked == [("cache", "org/m", COMMIT)]
    _hub(monkeypatch, cached=PLAIN)
    runtime.refuse_unread(str(snapshot), "vLLM")
    _hub(monkeypatch)
    with pytest.raises(ValueError, match="cannot tell"):
        runtime.refuse_unread(str(snapshot), "vLLM")


def test_a_local_directory_is_judged_by_its_folder_alone(tmp_path, monkeypatch):
    asked = _hub(monkeypatch)
    runtime.refuse_unread(str(tmp_path), "vLLM")
    (tmp_path / "quant").mkdir()
    with pytest.raises(ValueError, match="has a quant/ folder"):
        runtime.refuse_unread(str(tmp_path), "vLLM")
    assert not asked


@pytest.fixture
def offline_hub(tmp_path, monkeypatch):
    """`offline_hub(files)` is the Hub of tests/hub_support.py with these files. This process is
    offline: only what `hf download`, the installed huggingface_hub's, leaves on disk is read."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    source = tmp_path / "source"
    with local_hub(source, tmp_path / "cache") as hub:

        def of(files):
            for name in files:
                (source / name).parent.mkdir(parents=True, exist_ok=True)
                (source / name).write_text(name)
            return hub

        yield of


WITHOUT_QUANT = ("--exclude", "quant/*")


@pytest.mark.parametrize("where", ["cache", "local-dir"])
def test_a_download_is_read_offline_for_what_its_repo_has(where, offline_hub, tmp_path):
    hub = offline_hub(PLAIN)
    local = str(tmp_path / "local")
    into = ("--local-dir", local) if where == "local-dir" else ()
    path = local if into else str(hub.snapshot)
    hub.download(*into)
    assert not runtime.is_quantized(path)
    runtime.refuse_unread(path, "vLLM")


@pytest.mark.parametrize("files", [WHOLE, PARTIAL])
@pytest.mark.parametrize("where", ["cache", "local-dir"])
def test_a_download_without_its_quant_folder_is_incomplete(where, files, offline_hub, tmp_path):
    hub = offline_hub(files)
    local = str(tmp_path / "local")
    into = ("--local-dir", local) if where == "local-dir" else ()
    path = local if into else str(hub.snapshot)
    hub.download(*into, *WITHOUT_QUANT)
    assert sorted(f for f in os.listdir(path) if not f.startswith(".")) == PLAIN
    with pytest.raises(ValueError, match="is an incomplete download"):
        runtime.is_quantized(path)
    with pytest.raises(ValueError, match="has a quant/ folder"):
        runtime.refuse_unread(path, "vLLM")
    hub.download(*into)
    assert runtime.is_quantized(path)


@pytest.mark.parametrize("files", [PLAIN, WHOLE])
def test_the_named_command_settles_a_snapshot_without_its_file_list(files, offline_hub):
    """Such as one that an older huggingface_hub downloaded."""
    hub = offline_hub(files)
    hub.download(*WITHOUT_QUANT)
    hub.forget_the_file_list()
    with pytest.raises(ValueError, match="cannot tell") as refused:
        runtime.is_quantized(str(hub.snapshot))
    command = re.search("`(hf download .+?)`", str(refused.value))
    hub.download(command=shlex.split(command[1]))
    assert runtime.is_quantized(str(hub.snapshot)) == (files is WHOLE)


def _one_by_one(hub, local):
    for name in PLAIN:
        hub.download(name, "--local-dir", local)


def _by_an_older_release(hub, local):
    hub.download("--local-dir", local, *WITHOUT_QUANT)
    hub.forget_the_file_list(local)


@pytest.mark.parametrize("files", [PLAIN, WHOLE, PARTIAL])
@pytest.mark.parametrize("download", [_one_by_one, _by_an_older_release])
def test_a_local_dir_without_the_file_list_is_refused_until_the_named_command_runs(
    download, files, offline_hub, tmp_path
):
    hub, local = offline_hub(files), str(tmp_path / "a local dir")
    download(hub, local)
    assert sorted(f for f in os.listdir(local) if not f.startswith(".")) == PLAIN
    with pytest.raises(ValueError, match="cannot tell"):
        runtime.refuse_unread(local, "vLLM")
    with pytest.raises(ValueError, match="cannot tell") as refused:
        runtime.is_quantized(local)
    command = shlex.split(re.search("`(hf download .+?)`", str(refused.value))[1])
    assert command[command.index("--revision") + 1] == COMMIT
    hub.download(command=["org/m" if word == "REPO" else word for word in command])
    assert runtime.is_quantized(local) == (files is not PLAIN)
    if files is PLAIN:
        runtime.refuse_unread(local, "vLLM")


@pytest.mark.parametrize("line", ["d" * 40, ""])
def test_one_file_of_an_unlisted_revision_is_enough_to_refuse(line, offline_hub, tmp_path):
    local = tmp_path / "local"
    offline_hub(PLAIN).download("--local-dir", str(local))
    assert not runtime.is_quantized(str(local))
    record = local / ".cache" / "huggingface" / "download" / "config.json.metadata"
    record.write_text("\n".join([line, *record.read_text().split("\n")[1:]]))
    with pytest.raises(ValueError, match=f"--revision {line}" if line else "download REPO --local"):
        runtime.is_quantized(str(local))


@pytest.mark.parametrize("where", ["cache", "local-dir"])
def test_a_checkpoint_in_a_folder_of_its_repo_is_judged_by_that_folder(
    where, offline_hub, tmp_path
):
    hub = offline_hub([*(f"a/{name}" for name in WHOLE), *(f"b/{name}" for name in PLAIN)])
    local = tmp_path / "local"
    into = ("--local-dir", str(local)) if where == "local-dir" else ()
    root = local if into else hub.snapshot
    hub.download(*into, "--exclude", "a/quant/*")
    with pytest.raises(ValueError, match="is an incomplete download"):
        runtime.is_quantized(str(root / "a"))
    assert not runtime.is_quantized(str(root / "b"))


def test_only_the_downloaded_folders_of_a_local_dir_need_its_file_list(offline_hub, tmp_path):
    local = tmp_path / "local"
    offline_hub(["a/config.json"]).download("a/config.json", "--local-dir", str(local))
    with pytest.raises(ValueError, match="cannot tell"):
        runtime.is_quantized(str(local / "a"))
    (local / "made").mkdir()
    assert not runtime.is_quantized(str(local / "made"))


OLD, NEW = "a" * 40, "b" * 40
SETTINGS = "decision_config.json"
CPTC_REPO = [*WHOLE, SETTINGS]
PLAIN_REPO = [*PLAIN, SETTINGS]


@pytest.fixture
def revisions(tmp_path, monkeypatch):
    """`revisions(commit, files, *args)` runs `hf download *args` for a repo with these files at
    `commit`; their content names it, but for config.json, which no revision changes."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    def download(commit, files, *args, command=None):
        source = tmp_path / "revisions" / commit
        for name in files:
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            (source / name).write_text(name if name == "config.json" else f"{name} {commit}")
        with local_hub(source, tmp_path / "cache", commit) as hub:
            hub.download(*args, command=command)

    return download


def _refused_as_mixed(path):
    for read in (
        runtime.is_quantized,
        runtime.read_config,
        lambda path: runtime.refuse_unread(path, "vLLM"),
    ):
        with pytest.raises(ValueError, match="mixes the files of different revisions") as refused:
            read(path)
    return str(refused.value)


def test_layers_that_a_full_refresh_left_behind_are_refused(revisions, tmp_path):
    """The new revision is an ordinary checkpoint; `hf download` does not delete the old quant/."""
    local = str(tmp_path / "local")
    revisions(OLD, CPTC_REPO, "--local-dir", local)
    assert runtime.is_quantized(local)
    revisions(NEW, PLAIN_REPO, "--local-dir", local)
    assert os.path.isdir(os.path.join(local, "quant"))
    command = shlex.split(re.search("`(hf download REPO.+?)`", _refused_as_mixed(local))[1])
    assert command[command.index("--revision") + 1] == NEW
    fresh = str(tmp_path / "fresh")
    named = {"REPO": "org/m", "EMPTY_DIR": fresh}
    revisions(NEW, PLAIN_REPO, command=[named.get(word, word) for word in command])
    assert not runtime.is_quantized(fresh)
    runtime.refuse_unread(fresh, "vLLM")
    # The old revision again: every file in the directory is one that it has.
    revisions(OLD, CPTC_REPO, "--local-dir", local)
    assert runtime.is_quantized(local)


@pytest.mark.parametrize("first", [CPTC_REPO, PLAIN_REPO])
def test_a_full_refresh_to_a_quantized_revision_is_admitted(first, revisions, tmp_path):
    local = str(tmp_path / "local")
    revisions(OLD, first, "--local-dir", local)
    revisions(NEW, CPTC_REPO, "--local-dir", local)
    assert runtime.is_quantized(local)


@pytest.mark.parametrize(
    "refresh",
    [
        [SETTINGS],
        ["model.safetensors"],
        ["quant/quant.json"],
        ["--include", "quant/*"],
        ["--exclude", "quant/*"],
        ["--exclude", SETTINGS],
    ],
    ids=" ".join,
)
def test_a_partial_refresh_of_a_quantized_checkpoint_is_refused(refresh, revisions, tmp_path):
    local = str(tmp_path / "local")
    revisions(OLD, CPTC_REPO, "--local-dir", local)
    revisions(NEW, CPTC_REPO, *refresh, "--local-dir", local)
    _refused_as_mixed(local)


def test_a_file_that_no_answer_depends_on_may_be_of_another_revision(revisions, tmp_path):
    local = str(tmp_path / "local")
    revisions(OLD, [*CPTC_REPO, "README.md"], "--local-dir", local)
    revisions(NEW, [*CPTC_REPO, "README.md"], "README.md", "--local-dir", local)
    assert runtime.is_quantized(local)


def test_a_quantized_download_file_by_file_is_one_revision(revisions, tmp_path):
    local = tmp_path / "local"
    for name in CPTC_REPO:
        revisions(OLD, CPTC_REPO, name, "--local-dir", str(local))
    assert runtime.is_quantized(str(local))
    record = local / ".cache" / "huggingface" / "download" / f"{SETTINGS}.metadata"
    record.write_text("")
    assert "unreadable record" in _refused_as_mixed(str(local))


def test_a_temperature_refitted_in_a_download_is_admitted(revisions, tmp_path):
    local = tmp_path / "local"
    revisions(OLD, CPTC_REPO, "--local-dir", str(local))
    (local / SETTINGS).write_text("refitted")
    assert runtime.is_quantized(str(local))
    revisions(NEW, PLAIN_REPO, "--exclude", SETTINGS, "--local-dir", str(local))
    _refused_as_mixed(str(local))


def _made_here(local, files=CPTC_REPO):
    for name in files:
        (local / name).parent.mkdir(parents=True, exist_ok=True)
        (local / name).write_text("made here")


def test_a_checkpoint_made_here_is_refused_once_a_download_replaces_its_files(revisions, tmp_path):
    local = tmp_path / "local"
    _made_here(local)
    assert runtime.is_quantized(str(local))
    revisions(NEW, ["tokenizer.json"], "tokenizer.json", "--local-dir", str(local))
    assert runtime.is_quantized(str(local))
    revisions(NEW, PLAIN_REPO, "--local-dir", str(local))
    assert "quant/quant.json: not downloaded" in _refused_as_mixed(str(local))


def test_layers_added_to_a_download_need_their_own_temperature(revisions, tmp_path):
    local = tmp_path / "local"
    revisions(OLD, PLAIN_REPO, "--local-dir", str(local))
    _made_here(local, WHOLE[2:])
    _refused_as_mixed(str(local))
    (local / SETTINGS).write_text("refitted")
    assert runtime.is_quantized(str(local))


def test_a_refreshed_checkpoint_in_a_folder_of_its_repo_is_refused(revisions, tmp_path):
    local = tmp_path / "local"
    revisions(OLD, [f"a/{name}" for name in CPTC_REPO], "--local-dir", str(local))
    assert runtime.is_quantized(str(local / "a"))
    revisions(NEW, [f"a/{name}" for name in PLAIN_REPO], "--local-dir", str(local))
    _refused_as_mixed(str(local / "a"))


def test_apply_refuses_layers_the_torso_lacks(tmp_path):
    os.makedirs(tmp_path / "quant")
    (tmp_path / "quant" / "quant.json").write_text(
        json.dumps({"format": "fp8", "layers": ["layers.9.x"]})
    )
    with pytest.raises(ValueError, match="doesn't have"):
        runtime.apply(torch.nn.Module(), str(tmp_path))


def test_a_stored_form_the_layers_cannot_hold_is_refused(code):
    name, shapes = "layers.0.q", {"layers.0.q": (32, 64)}
    words, s_in, s_out, scale, _ = _cptc_layer(code, 32, 64, 0)
    cfg = {
        "format": "cptc",
        "layers": [name],
        "code_of": {name: "4"},
        "codes": {"4": code.to_dict()},
    }
    good = {
        f"{name}.words": words,
        f"{name}.s_in": s_in,
        f"{name}.s_out": s_out,
        f"{name}.scale": torch.tensor(scale),
    }
    runtime.check(cfg, good, shapes, "x")
    gptq = {"format": "int", "bits": 4, "group": 32, "layers": [name]}
    q, scales, zeros, _ = rounding.gptq(torch.randn(32, 64), torch.eye(64), group=32, block=32)
    ints = {
        f"{name}.packed": runtime.pack_nibbles(q),
        f"{name}.scales": scales,
        f"{name}.zeros": zeros,
    }
    runtime.check(gptq, ints, shapes, "x")

    k3 = cptc.Code.make(3, 8, code.table).to_dict()
    short = {**code.to_dict(), "table": [0.0]}
    without = {k: v for k, v in good.items() if not k.endswith("s_in")}
    for config, weights, why in [
        ({**cfg, "layers": []}, good, "no quantized layers"),
        ({**cfg, "format": "awq"}, good, "unknown quantized format"),
        ({**cfg, "format_version": 2}, good, "version 2"),
        ({**cfg, "codes": {"4": k3}}, good, "holds a K=3 table"),
        ({**cfg, "codes": {"3": k3}, "code_of": {name: "3"}}, good, "words is"),
        ({**cfg, "codes": {"4": short}}, good, "holds 127 values"),
        ({**cfg, "code_of": {}}, good, "is missing"),
        (cfg, without, "s_in is not stored"),
        (cfg, {**good, f"{name}.words": words.long()}, "words is torch.int64"),
        ({**gptq, "bits": 3}, ints, "4-bit codes, not 3-bit"),
        ({**gptq, "group": 16}, ints, "scales is"),
        ({**gptq, "group": 48}, ints, "do not split"),
    ]:
        with pytest.raises(ValueError, match=why):
            runtime.check(config, weights, shapes, "x")


# ---------------------------------------------------------------- the benchmark's scoring


def test_typed_decisions_rows_become_examples():
    import quant_bench

    case = {
        "id": "c0",
        "state": {"x": 1},
        "questions": {
            "a": {
                "type": "noul",
                "instructions": "Is it?",
                "criteria": {"false": "no", "true": "yes"},
            },
            "b": {"type": "choice", "instructions": "Which?", "criteria": {"p": "P", "q": "Q"}},
            "c": {"type": "score", "instructions": "How much?", "criteria": ["lo", "mid", "hi"]},
        },
        "gold": {
            "a": {"probabilities": {"false": 0.3, "true": 0.7}},
            "b": {"probabilities": {"p": 0.2, "q": 0.8}},
            "c": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}},
        },
    }
    a, b, c = quant_bench.to_examples([case])
    assert [e.task for e in (a, b, c)] == ["c0/a", "c0/b", "c0/c"]
    assert (a.kind, a.label, a.target) == ("noul", 1, pytest.approx([0.3, 0.7]))
    assert (b.kind, b.label, b.target) == ("choice", 1, [0.2, 0.8])
    assert (c.kind, c.label, c.target) == ("score", 2, [0.1, 0.2, 0.7])


def test_top_ece_and_kl():
    import quant_bench

    assert quant_bench.top_ece([(0.9, True)] * 9 + [(0.9, False)]) == pytest.approx(0.0)
    assert quant_bench.top_ece([(0.95, False)] * 4) == pytest.approx(0.95)
    assert quant_bench.kl([0.5, 0.5], [0.5, 0.5]) == 0
    assert quant_bench.kl([1.0, 0.0], [0.5, 0.5]) == pytest.approx(math.log(2))


def test_weight_bytes_count_what_an_fp8_weight_holds():
    import quant_bench

    torchao = pytest.importorskip("torchao.quantization")
    lin = torch.nn.Sequential(torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16))
    assert quant_bench._weight_bytes(lin) == 64 * 32 * 2
    torchao.quantize_(lin, torchao.Float8WeightOnlyConfig())
    assert 64 * 32 <= quant_bench._weight_bytes(lin) < 64 * 32 * 1.2


def test_reuse_decoded_changes_no_output(code):
    import quant_bench

    words, s_in, s_out, scale, _ = _cptc_layer(code, 32, 64, 0)
    q, scales, zeros, _ = rounding.gptq(torch.randn(16, 32), torch.eye(32), group=32, block=32)
    model = torch.nn.Sequential(
        runtime.CPTCLinear(words, s_in, s_out, scale, code),
        runtime.IntGroupLinear(runtime.pack_nibbles(q), scales, zeros, bits=4, group=32),
    )
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    want = model(x)
    quant_bench.reuse_decoded(model)
    model[0].words.zero_()  # the stored codes are not read again
    model[1].packed.zero_()
    assert torch.equal(model(x), want)


def test_the_benchmark_measures_the_gpu_it_loads(tmp_path, monkeypatch):
    """`--device cuda:1` with cuda:0 current: memory, peaks, synchronization and the name are all
    cuda:1's. The CUDA calls are stubs that answer per device."""
    import quant_bench
    from typer.testing import CliRunner

    from strands_decider import decision

    seen = []

    def stub(name, values):
        def call(device=None):
            seen.append((name, device))
            return values.get(device, "the current GPU's")

        monkeypatch.setattr(torch.cuda, name, call)

    stub("synchronize", {})
    stub("reset_peak_memory_stats", {})
    stub("memory_allocated", {"cuda:1": 11})
    stub("max_memory_allocated", {"cuda:1": 12})
    stub("get_device_name", {"cuda:1": "GPU one"})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = self.torso = torch.nn.Linear(2, 2, bias=False)
            self.config = type(
                "C", (), {"temperature": 1.0, "ordinal_smoothing": 0.0, "max_length": 64}
            )

        def to(self, device):
            seen.append(("model", device))
            return self

    class Engine:
        def evaluate(self, request):
            return None

    def load_engine(checkpoint, *, device, quant_mode, host_embeddings):
        seen.append(("engine", device))
        return Engine()

    def logits(model, examples, *, device, batch_size, max_length):
        seen.append(("logits", device))
        lo = torch.tensor([[0.0, 1.0]] * len(examples))
        return lo, torch.tensor([e.label for e in examples]), torch.tensor([2] * len(lo)), examples

    question = {"type": "noul", "instructions": "Is it?", "criteria": {"false": "n", "true": "y"}}
    cases = [
        {"id": f"c{i}", "state": "s", "questions": {"a": question},
         "gold": {"a": {"probabilities": {"false": 1 - p, "true": p}}}}
        for i, p in enumerate((0.9, 0.2, 0.8))
    ]  # fmt: skip
    monkeypatch.setattr(quant_bench, "typed_decisions_cases", lambda split: cases)
    monkeypatch.setattr(quant_bench.StrandsDeciderModel, "load", lambda *a, **k: Model())
    monkeypatch.setattr(quant_bench, "collect_logits", logits)
    monkeypatch.setattr(decision, "load_decision_engine", load_engine)
    ck = tmp_path / "ck"
    ck.mkdir()
    out = tmp_path / "out"
    args = ["run", str(ck), "--out", str(out), "--device", "cuda:1", "--latency-n", "1"]
    res = CliRunner().invoke(quant_bench.app, args)
    assert res.exit_code == 0, (res.output, res.exception)
    names = {n for n, _ in seen}
    assert {"synchronize", "reset_peak_memory_stats", "engine", "model", "logits"} <= names
    assert {device for _, device in seen} == {"cuda:1"}
    result = json.loads((out / "result.json").read_text())
    assert result["gpu"] == "GPU one"
    assert result["temperature"]["installed"] == result["temperature"]["shipped"] == 1.0
    memory = result["memory"]
    assert memory["allocated_after_load_bytes"] == memory["serving_allocated_bytes"] == 11
    assert memory["peak_allocated_eval_bytes"] == memory["serving_peak_bytes"] == 12

    # A finished run is not overwritten, and a run does not write into its checkpoint.
    assert CliRunner().invoke(quant_bench.app, args).exit_code == 2
    args[args.index("--out") + 1] = str(ck / "bench")
    assert CliRunner().invoke(quant_bench.app, args).exit_code == 2
    assert os.listdir(ck) == []
