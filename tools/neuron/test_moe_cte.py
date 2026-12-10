"""One rank's local experts (Gemma 4 26B-A4B: D 2816, I 704, top 8 of 128) at T tokens: the fused
dense-masked path (every local expert on every token) against the NKI Library's blockwise MoE kernel
(moe_cte's shard_on_i_hybrid: blocks of B rows of one expert, a dynamic loop that stops at the last
real block). The routing tables (token_position_to_id, block_to_expert, conditions) are built on the
host here, so this times the expert compute only. Prints warm p50 per path and the error vs float32.

  NEURON_RT_VISIBLE_CORES=48 python tools/neuron/test_moe_cte.py T EL B NUM_STATIC [skew]
"""

import math
import sys
import time

import nki
import torch
import torch_neuronx  # noqa: F401
from nkilib.core.moe.moe_cte.bwmm_shard_on_I import blockwise_mm_baseline_shard_intermediate_hybrid
from nkilib.core.utils.common_types import ActFnType
from torch_neuronx.nki_hop import wrap_nki

sys.path.insert(0, __import__("os").path.dirname(__file__))
if "--nopatch" not in sys.argv:
    import nki_moe_gelu

    nki_moe_gelu.install()

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
EL = int(sys.argv[2]) if len(sys.argv) > 2 else 16
B = int(sys.argv[3]) if len(sys.argv) > 3 else 256
NS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SKEW = float(sys.argv[5]) if len(sys.argv) > 5 and not sys.argv[5].startswith("-") else 60.0
OPT = dict(a[2:].split("=") for a in sys.argv if a.startswith("--") and "=" in a)
E, K, D, I = (  # noqa: E741
    int(OPT.get("e", 128)),
    int(OPT.get("k", 8)),
    int(OPT.get("d", 2816)),
    int(OPT.get("i", 704)),
)
ACT = OPT.get("act", "gelu")  # gelu (Gemma's tanh approximation) or silu
IP = int(OPT.get("ipad", 0))  # the kernel's I, zero-padded
N = (
    math.ceil(T * min(K, EL) / B) + EL
)  # static upper bound on blocks (every expert's last block padded)
dev = torch.device("neuron", 0)
g = torch.Generator().manual_seed(0)
x = (torch.randn(T, D, generator=g) * 0.5).to(torch.bfloat16)
wgu = (torch.randn(EL, D, 2 * I, generator=g) * 0.02).to(torch.bfloat16)  # [n, D, gate | up]
wd = (torch.randn(EL, I, D, generator=g) * 0.02).to(torch.bfloat16)
p = torch.ones(E)
p[0] = SKEW
p[1:4] = 8.0
ids = torch.stack([torch.multinomial(p, K, replacement=False, generator=g) for _ in range(T)])
w = torch.rand(T, K, generator=g)
w = w / w.sum(1, keepdim=True)
comb = ((ids[:, :, None] == torch.arange(EL)[None, None]).float() * w[:, :, None]).sum(1)  # [T, EL]

# Host routing tables: each local expert's tokens in order, padded to whole blocks with token T.
tok_pos, blk_exp = [], []
for e in range(EL):
    toks = (ids == e).any(1).nonzero().flatten().tolist()
    nb = math.ceil(len(toks) / B)
    toks += [T] * (nb * B - len(toks))
    tok_pos += toks
    blk_exp += [e] * nb
real = len(blk_exp)
tok_pos += [T] * ((N - real) * B)
blk_exp += [EL - 1] * (N - real)
cond = [1] * real + [0] * (N - real + 1)
print(
    f"T {T} EL {EL} B {B} N {N} real blocks {real} routed rows {int((ids < EL).sum())} "
    f"dense rows {T * EL} num_static {NS} kernel I {max(IP, I)}",
    flush=True,
)

xp = torch.cat([x, torch.zeros(1, D, dtype=x.dtype)])
# The custom kernel's per-core halves of I: [2, EL, D, gate half | up half] and [2, EL, I/2, D].
HI = I // 2
wgu_si = torch.stack(
    [
        torch.cat([wgu[:, :, c * HI : (c + 1) * HI], wgu[:, :, I + c * HI : I + (c + 1) * HI]], -1)
        for c in range(2)
    ]
).contiguous()
wd_si = torch.stack([wd[:, c * HI : (c + 1) * HI] for c in range(2)]).contiguous()
aff = torch.cat([comb, torch.zeros(1, EL)]).to(torch.bfloat16).reshape(-1, 1)
IK = max(IP, I)
gu4 = torch.nn.functional.pad(wgu.reshape(EL, D, 2, I), (0, IK - I)).contiguous()
wdk = torch.nn.functional.pad(wd, (0, 0, 0, IK - I)).contiguous()
tpi = torch.tensor(tok_pos, dtype=torch.int32)
bte = torch.tensor(blk_exp, dtype=torch.int32).reshape(N, 1)
cnd = torch.tensor(cond, dtype=torch.int32)


@nki.jit
def moe_gelu(xp, aff, gu4, wd, tpi, bte, cnd, block_size: int, num_static_block: int):
    """The hybrid kernel with Gemma's GELU-tanh, taking only tensors and ints (Dynamo can't proxy
    moe_cte's spec dataclass or the activation enum)."""
    return blockwise_mm_baseline_shard_intermediate_hybrid(
        conditions=cnd,
        hidden_states=xp,
        expert_affinities_masked=aff,
        gate_up_proj_weight=gu4,
        down_proj_weight=wd,
        block_size=block_size,
        token_position_to_id=tpi,
        block_to_expert=bte,
        num_static_block=num_static_block,
        activation_function=ACTFN,
    )


ACTFN = ActFnType.GELU_Tanh_Approx if ACT == "gelu" else ActFnType.SiLU
KERNEL = wrap_nki(moe_gelu)


def dense(x, wgu, wd, comb):
    h = torch.matmul(x, wgu.permute(1, 0, 2).reshape(D, EL * 2 * I)).reshape(T, EL, 2 * I)
    gate = h[..., :I]
    m = (
        torch.nn.functional.gelu(gate, approximate="tanh")
        if ACT == "gelu"
        else torch.nn.functional.silu(gate)
    ) * h[..., I:]
    m = (m * comb[:, :, None]).to(x.dtype).reshape(T, EL * I)
    return torch.matmul(m, wd.reshape(EL * I, D)).float()


from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices  # noqa: E402
from nkilib.core.subkernels.indexed_flatten import indexed_flatten  # noqa: E402

FNZ = wrap_nki(nki.jit()(find_nonzero_indices))
FLAT = wrap_nki(nki.jit()(indexed_flatten))
F_LEN = min(128, T // 16)


def route(comb):
    """Device routing tables from the [T, EL] combine weights (vLLM-Neuron's build_blockwise_mapping
    pattern): find_nonzero_indices lists each expert's tokens and counts them, indexed_flatten lays
    the lists out at whole-block offsets; block_to_expert and conditions are small torch ops."""
    mask = (comb != 0).to(torch.float32)
    zero = torch.zeros(1, dtype=torch.int32, device=comb.device)
    idx, counts = FNZ[2](input_tensor=mask, col_start_id=zero, n_cols=EL, chunk_size=T)
    nb = torch.ceil(counts.to(torch.float32) / B)  # blocks per expert, float math (exact)
    tril = torch.tril(torch.ones(EL, EL, device=comb.device))
    incl = (tril @ nb[:, None])[:, 0]
    offs = ((incl - nb) * (B // F_LEN)).to(torch.int32)
    tpi = FLAT[2](
        input_tensor=idx,
        f_len=F_LEN,
        output_len=N * B + T,
        row_offsets=offs,
        row_offsets_start=zero,
        padding_val=-1,
    )[: N * B]
    tpi = torch.where(tpi < 0, torch.full_like(tpi, T), tpi)
    blocks = torch.arange(N, device=comb.device, dtype=torch.float32)
    bte = (blocks[None, :] >= incl[:, None]).to(torch.float32).sum(0).clamp(max=EL - 1)
    cnd = torch.cat([(blocks < incl[-1]).to(torch.int32), zero])
    return tpi, bte.to(torch.int32).reshape(N, 1), cnd


def routed(x, comb, gu4, wd):
    tpi, bte, cnd = route(comb)
    xp = torch.cat([x, torch.zeros(1, D, dtype=x.dtype, device=x.device)])
    aff = torch.cat([comb, torch.zeros(1, EL, dtype=comb.dtype, device=x.device)]).reshape(-1, 1)
    return blockwise(xp, aff, gu4, wd, tpi, bte, cnd)


from nki_routed_experts import routed_experts  # noqa: E402

CUSTOM = wrap_nki(routed_experts)


def custom(x, comb, wgu, wd):
    """The routed-experts kernel (tools/neuron/nki_routed_experts.py) with its token lists from
    find_nonzero_indices: only routed rows are computed."""
    dv = x.device
    mask = (comb != 0).to(torch.float32)
    zero = torch.zeros(1, dtype=torch.int32, device=dv)
    idx, counts = FNZ[2](input_tensor=mask, col_start_id=zero, n_cols=EL, chunk_size=T)
    pad = (T + torch.arange(T, device=dv, dtype=torch.int32) % 128)[None, :].expand(EL, T)
    idx = torch.where(idx < 0, pad, idx).reshape(EL, T // 128, 128)
    UNR = int(OPT.get("unroll", 1))
    nch = torch.ceil(counts.to(torch.float32) / (128 * UNR)).to(torch.int32).reshape(1, EL)
    if "maxit" in OPT:  # timing breakdown: cap every expert's iterations
        nch = torch.clamp(nch, max=int(OPT["maxit"]))
    xp = torch.cat([x, torch.zeros(128, D, dtype=x.dtype, device=dv)])
    aff = torch.cat([comb.float(), torch.zeros(128, EL, device=dv)]).reshape(-1, 1)
    if "--printnch" in sys.argv:
        return nch, counts
    out = CUSTOM[(2,)](
        xp,
        idx,
        nch,
        aff,
        wgu,
        wd,
        barrier=int(OPT.get("barrier", 0)),
        unroll=UNR,
        prefetch=int(OPT.get("prefetch", 1)),
    ).reshape(2, T + 128, D)
    return (out[0] + out[1])[:T]


from strands_decider.backends.neuron_moe_nki import _kernels  # noqa: E402

_kernels()  # wrapped before torch.compile traces module() (neuron_moe_nki._kernels)


def module(x, comb, e_gu, e_down):
    """strands_decider.backends.neuron_moe_nki.routed_experts on the model's weight layout."""
    from strands_decider.backends.neuron_moe_nki import routed_experts

    return routed_experts(x, comb, e_gu, e_down).float()


def kernel_only(xk, idxk, nchk, affk, wgu, wd):
    return CUSTOM[(2,)](xk, idxk, nchk, affk, wgu, wd)


# Host-built inputs for kernel_only.
_lists = [((ids == e).any(1).nonzero().flatten()).tolist() for e in range(EL)]
idxk = torch.tensor(
    [[lst[i] if i < len(lst) else T + i % 128 for i in range(T)] for lst in _lists],
    dtype=torch.int32,
).reshape(EL, T // 128, 128)
nchk = torch.tensor([[math.ceil(len(lst) / 128) for lst in _lists]], dtype=torch.int32)
if "maxit" in OPT:
    nchk = torch.clamp(nchk, max=int(OPT["maxit"]))
xk = torch.cat([x, torch.zeros(128, D, dtype=x.dtype)])
affk = torch.cat([comb, torch.zeros(128, EL)]).reshape(-1, 1).float()


def blockwise(xp, aff, gu4, wd, tpi, bte, cnd):
    out = KERNEL[(2,)](xp, aff, gu4, wd, tpi, bte, cnd, block_size=B, num_static_block=NS)
    return out[:T].float()


with torch.no_grad():
    ref = dense(x.float(), wgu.float(), wd.float(), comb)
    if "--libref" in sys.argv:  # the NKI Library's own torch reference on these routing tables
        from nkilib.core.moe.moe_cte.bwmm_shard_on_I_torch import (
            blockwise_mm_baseline_shard_intermediate_hybrid_torch_ref as lref,
        )
        from nkilib.core.utils.common_types import ExpertAffinityScaleMode

        lo = lref(
            cnd,
            xp,
            aff,
            gu4,
            wdk,
            B,
            tpi,
            bte,
            num_static_block=NS,
            activation_function=ACTFN,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        )["output"]
        print(
            f"library torch ref vs dense fp32: rel err {float((lo[:T].float() - ref).abs().max() / ref.abs().max()):.4f}",
            flush=True,
        )
    runs = (
        ("dense", dense, (x, wgu, wd, comb.to(torch.bfloat16))),
        ("moe_cte", blockwise, (xp, aff, gu4, wdk, tpi, bte, cnd)),
        ("route", route, (comb.to(torch.bfloat16),)),
        ("routed", routed, (x, comb.to(torch.bfloat16), gu4, wdk)),
        ("custom", custom, (x, comb.to(torch.bfloat16), wgu_si, wd_si)),
        ("kernel_only", kernel_only, (xk, idxk, nchk, affk, wgu_si, wd_si)),
        ("module", module, (x, comb.float(), wgu.permute(1, 0, 2).contiguous(), wd)),
    )
    only = OPT.get("only")
    for name, fn, args in runs:
        if only and name not in only.split(","):
            continue
        args = [a.to(dev) for a in args]
        f = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        try:
            t0 = time.time()
            r = f(*args)
            torch.neuron.synchronize()
            first = time.time() - t0
        except Exception as ex:
            print(f"{name}: FAILED {str(ex)[:2000]}", flush=True)
            continue
        if OPT.get("profile"):  # device trace of 3 executions (torch-neuronx profiler)
            from torch.profiler import ProfilerActivity, profile
            from torch_neuronx.profiling import NeuronConfig, ProfileMode

            pdir = f"{OPT['profile']}/{name}"
            cfg = NeuronConfig(modes=[ProfileMode("device")], profile_output_dir=pdir)
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                experimental_config=cfg,
            ):
                for _ in range(3):
                    f(*args)
                    torch.neuron.synchronize()
            print(f"{name}: profile in {pdir}", flush=True)
        xs = []
        for _ in range(20):
            t0 = time.perf_counter()
            r = f(*args)
            torch.neuron.synchronize()
            xs.append((time.perf_counter() - t0) * 1e3)
        if name == "custom" and "--printnch" in sys.argv:
            print(
                f"glue only (find_nonzero_indices + torch): warm p50 {sorted(xs)[10]:.3f} ms",
                flush=True,
            )
            continue
        if name == "kernel_only":
            print(f"kernel_only: warm p50 {sorted(xs)[10]:.3f} ms", flush=True)
            continue
        if name == "route":
            t_, b_, c_ = (a.cpu() for a in r)
            print(
                f"route: first {first:.1f} s, warm p50 {sorted(xs)[10]:.3f} ms, tables match host: "
                f"tpi {bool((t_ == tpi).all())} bte {bool((b_ == bte).all())} cnd {bool((c_ == cnd).all())}",
                flush=True,
            )
            continue
        rc = r.cpu()
        err = float((rc - ref).abs().max() / ref.abs().max())
        if name != "dense":  # where the kernel's rows go wrong
            none = (comb == 0).all(1)
            rowerr = (rc - ref).abs().amax(1) / ref.abs().max()
            cos = torch.nn.functional.cosine_similarity(rc, ref, dim=1)
            print(
                f"  rows with no local expert: max |out| {float(rc[none].abs().max()) if none.any() else 0:.4f}; "
                f"bad rows (>0.05) {int((rowerr > 0.05).sum())}/{T}; cos p50 {float(cos.median()):.4f} "
                f"min {float(cos.min()):.4f}; norm ratio p50 {float((rc.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-9)).median()):.4f}",
                flush=True,
            )
            bad = (rowerr > 0.05).nonzero().flatten()[:8].tolist()
            print(
                "  first bad rows",
                bad,
                "their local experts",
                [(ids[t][ids[t] < EL]).tolist() for t in bad[:4]],
                flush=True,
            )
        print(
            f"{name}: first {first:.1f} s, warm p50 {sorted(xs)[10]:.3f} ms, rel err vs fp32 {err:.4f}",
            flush=True,
        )
