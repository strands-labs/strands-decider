"""Routed experts for the Neuron backend: a rank's local experts on only the tokens routed to them.

`routed_experts(x, comb, e_gu, e_down)` returns what the dense-masked path computes,
sum over the local experts e of comb[:, e] * expert_e(x), but each expert runs only on the tokens
whose top k include it. The token lists come from the NKI Library's find_nonzero_indices; the
experts run in an NKI kernel (`_build_kernel`):

For each local expert in turn, both physical cores of the LNC=2 NeuronCore load their half of the
expert's intermediate dimension (gate/up columns and down-projection rows) into SBUF once, then
run a dynamic loop over the expert's 128-token chunks: gather the chunk's rows of x (indirect
DMA), transpose them on the PE, gate/up projection, GELU(tanh)(gate) * up, transpose, down
projection over the core's half, scale each row by its routing weight, and add the rows into the
core's own bf16 partial sums in HBM (DMA read-modify-write). After a barrier the two cores add
the partials into the bf16 result, each for every other 128-row tile. Both cores run the same
trip counts (with the cores on different experts, dynamic loops of 8 or more iterations hung
the core). Each expert's first chunk runs outside the dynamic loop. At LNC=1 (`lnc()`) the one
core takes the whole intermediate dimension and its sums are the result.

Imports of torch-neuronx, nki and nkilib happen on first use, so this module imports anywhere.
"""

from __future__ import annotations

from typing import Any

P = 128
PSUM_F = 512
ROWS_MAX = 16384  # longest prompt find_nonzero_indices takes as one chunk (routed_experts)
FNZ_CHUNK = 4096  # its chunk past that, at LNC=2
_CACHE: dict[str, Any] = {}

# NKI 0.8 (Neuron SDK 2.34) moved the LNC barrier to nki.lnc and deprecated nki.isa's. Resolved here,
# outside the traced code: torch.compile can't trace an import that fails (NKI 0.7 has no nki.lnc).
try:
    from nki.lnc import core_barrier as _lnc_core_barrier
except ImportError:
    _lnc_core_barrier = None


def lnc() -> int:
    """Physical cores per logical NeuronCore: NEURON_LOGICAL_NC_CONFIG, which torch-neuronx sets
    on import when unset (2 on trn2). Call it only after torch-neuronx has been imported (the ranks
    do, in neuron_model): before that, an unset variable reads as this function's own default of
    2, not as the runtime's choice."""
    import os

    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def _build_kernel(ncores: int = 2, static_chunks: int = 1) -> Any:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    core_barrier = _lnc_core_barrier or nisa.core_barrier

    @nki.jit  # type: ignore[untyped-decorator]
    def routed_kernel(x: Any, idx: Any, nch: Any, aff: Any, wgu: Any, wd: Any) -> Any:
        """x [T, D] bf16; idx [EL, T/P, P] int32: each expert's token ids, then T + slot in the
        unused slots of its last chunk (they gather row T - 1, weigh 0, and add to partial row
        T + slot, unique in the chunk); nch [1, EL] int32: chunks per expert; aff [(T+P)*EL, 1]
        float32: token t's weight for expert e at t*EL + e (0 for t >= T); wgu [D, EL, 2I]
        (gate | up), wd [EL, I, D]: the model's layout. Returns [T, D] bf16."""
        _, EL, I2 = wgu.shape
        inter = I2 // 2
        H = inter // ncores
        NCH = idx.shape[1]
        T = NCH * P
        TP, D = T + P, x.shape[1]
        KD = D // P
        KH = (H + P - 1) // P
        core = nl.program_id(axis=0) if ncores > 1 else 0
        out = nl.ndarray((ncores * TP, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        base = core * TP

        zero = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        for r in range(TP // P):
            nisa.dma_copy(dst=out[base + r * P : base + (r + 1) * P, 0:D], src=zero)

        ident = nl.shared_identity_matrix(P, dtype=nl.bfloat16)
        idx2 = idx.reshape((EL * NCH, P))

        row = EL * I2  # rows of wgu are EL * 2I apart

        for e in range(EL):
            # This core's half of the expert: gate columns core*H.., up columns I + core*H.., down
            # rows core*H..; one strided DMA per gate/up half over the KD row tiles, and one for
            # the whole down-projection tiles.
            wg = nl.ndarray((P, KD, 2 * H), dtype=nl.bfloat16, buffer=nl.sbuf)
            for half, c0 in ((0, core * H), (1, inter + core * H)):
                nisa.dma_copy(
                    dst=wg[0:P, 0:KD, half * H : (half + 1) * H],
                    src=wgu.ap([[row, P], [P * row, KD], [1, H]], offset=e * I2 + c0),
                )
            wdn = nl.ndarray((P, KH, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            kf, r0 = H // P, core * H
            if kf:
                nisa.dma_copy(
                    dst=wdn[0:P, 0:kf, 0:D],
                    src=wd.ap([[D, P], [P * D, kf], [1, D]], offset=(e * inter + r0) * D),
                )
            if H % P:
                nisa.dma_copy(dst=wdn[0 : H % P, kf, 0:D], src=wd[e, r0 + kf * P : r0 + H, 0:D])
            cnt_d = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cnt_d, src=nch[0:1, e : e + 1])
            cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=cnt, src=cnt_d)
            n_chunks = nisa.scalar_load(cnt)

            def chunk(j: Any, e: int = e, wg: Any = wg, wdn: Any = wdn) -> None:
                tok = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                if isinstance(j, int):  # a static chunk
                    nisa.dma_copy(
                        dst=tok, src=idx2[e * NCH + j : e * NCH + j + 1, 0:P].reshape((P, 1))
                    )
                else:
                    nisa.dma_copy(
                        dst=tok,
                        src=idx2.ap(
                            pattern=[[1, P], [1, 1]],
                            offset=e * NCH * P,
                            scalar_offset=j,
                            indirect_dim=0,
                        ),
                    )
                xs = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                tok_x = nl.ndarray(
                    (P, 1), dtype=nl.int32, buffer=nl.sbuf
                )  # padding slots: row T - 1
                nisa.tensor_scalar(dst=tok_x, data=tok, op0=nl.minimum, operand0=T - 1)
                nisa.dma_copy(
                    dst=xs,
                    src=x.ap([[D, P], [1, D]], offset=0, vector_offset=tok_x, indirect_dim=0),
                )
                addr = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=addr, data=tok, op0=nl.multiply, operand0=EL, op1=nl.add, operand1=e
                )
                af = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=af,
                    src=aff.ap([[1, P], [1, 1]], offset=0, vector_offset=addr, indirect_dim=0),
                )

                xT = nl.ndarray((P, KD, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                for k in range(KD):
                    tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=tp,
                        stationary=xs[0:P, k * P : (k + 1) * P],
                        moving=ident,
                        is_transpose=True,
                    )
                    nisa.tensor_copy(dst=xT[0:P, k, 0:P], src=tp)

                h = nl.ndarray((P, 2 * H), dtype=nl.float32, buffer=nl.sbuf)
                for n0 in range(0, 2 * H, PSUM_F):
                    nsz = min(PSUM_F, 2 * H - n0)
                    ps = nl.ndarray((P, PSUM_F), dtype=nl.float32, buffer=nl.psum)
                    for k in range(KD):
                        nisa.nc_matmul(
                            dst=ps[0:P, 0:nsz],
                            stationary=xT[0:P, k, 0:P],
                            moving=wg[0:P, k, n0 : n0 + nsz],
                            accumulate=(k > 0),
                        )
                    nisa.tensor_copy(dst=h[0:P, n0 : n0 + nsz], src=ps[0:P, 0:nsz])

                g = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=g, op=nl.gelu_apprx_tanh, data=h[0:P, 0:H], scale=1.0)
                m = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=m, data1=g, data2=h[0:P, H : 2 * H], op=nl.multiply)

                mT = nl.ndarray((P, KH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                for k in range(KH):
                    ksz = min(P, H - k * P)
                    tp2 = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=tp2[0:ksz, 0:P],
                        stationary=m[0:P, k * P : k * P + ksz],
                        moving=ident,
                        is_transpose=True,
                    )
                    nisa.tensor_copy(dst=mT[0:ksz, k, 0:P], src=tp2[0:ksz, 0:P])

                y = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                for n0 in range(0, D, PSUM_F):
                    nsz = min(PSUM_F, D - n0)
                    ps2 = nl.ndarray((P, PSUM_F), dtype=nl.float32, buffer=nl.psum)
                    for k in range(KH):
                        ksz = min(P, H - k * P)
                        nisa.nc_matmul(
                            dst=ps2[0:P, 0:nsz],
                            stationary=mT[0:ksz, k, 0:P],
                            moving=wdn[0:ksz, k, n0 : n0 + nsz],
                            accumulate=(k > 0),
                        )
                    nisa.tensor_scalar(
                        dst=y[0:P, n0 : n0 + nsz],
                        data=ps2[0:P, 0:nsz],
                        op0=nl.multiply,
                        operand0=af,
                    )

                dst = out.ap([[D, P], [1, D]], offset=base * D, vector_offset=tok, indirect_dim=0)
                nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add)

            # The first `static_chunks` chunks run outside the dynamic loop, so the scheduler can
            # overlap them with the neighbouring experts' weight loads and chunks (one rank, 32
            # local experts at 256-2,048 tokens: -19..-23 %; 2 chunks gain less). Past an expert's
            # count a chunk holds padding slots only (weight 0, rows T..), which add nothing.
            ns = min(static_chunks, NCH)
            for j in range(ns):
                chunk(j)
            nl.fori_loop(ns, n_chunks, chunk)
        if ncores == 1:  # LNC=1: the one core's sums are the result (rows T.. are padding)
            return out
        # Both cores' partial sums into the result: after a barrier, each core adds the two halves
        # for every other 128-row tile.
        res = nl.ndarray((T, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        core_barrier(out, (0, 1))
        for r in range(core, T // P, 2):
            a = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
            b = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=a, src=out[r * P : (r + 1) * P, 0:D])
            nisa.dma_copy(dst=b, src=out[TP + r * P : TP + (r + 1) * P, 0:D])
            sm = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sm, data1=a, data2=b, op=nl.add)
            nisa.dma_copy(dst=res[r * P : (r + 1) * P, 0:D], src=sm)
        return res

    return routed_kernel


def _kernels() -> tuple[Any, Any]:
    """The wrapped kernels, built once. Call it before torch.compile traces routed_experts: on
    Python 3.12, Dynamo can't trace wrap_nki's inspect.signature of the kernel (it reads the
    function's module globals: "SourcelessBuilder.create does not know how to wrap
    SourceFileLoader"); Python 3.14's inspect traces."""
    if not _CACHE:
        import nki
        from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices
        from torch_neuronx.nki_hop import wrap_nki

        _CACHE["fnz"] = wrap_nki(nki.jit()(find_nonzero_indices))
        _CACHE["experts"] = wrap_nki(_build_kernel(lnc()))
    return _CACHE["fnz"], _CACHE["experts"]


def routed_experts(x: Any, comb: Any, e_gu: Any, e_down: Any) -> Any:
    """x [T, D] (bf16), comb [T, EL] float32 routing weights (0 where the expert isn't in the
    token's top k), e_gu [D, EL, 2I], e_down [EL, I, D]: sum_e comb[:, e] * expert_e(x) as bf16
    [T, D], computing each expert on its routed tokens only."""
    import torch

    fnz, experts = _kernels()
    t, d = x.shape
    el = comb.shape[1]
    n = lnc()
    # find_nonzero_indices holds a whole chunk of tokens in each SBUF partition (8 bytes per token):
    # past ~24K tokens one chunk overflows it (NCC_INKI016).
    if t > ROWS_MAX and n == 1:
        # Its multi-chunk path needs LNC=2, so at LNC=1 long prompts run in equal slices of at
        # most ROWS_MAX rows (rows are independent; each slice reloads the experts' weights).
        k = -(-t // ROWS_MAX)
        step = -(-t // (k * P)) * P
        return torch.cat(
            [
                routed_experts(x[r : r + step], comb[r : r + step], e_gu, e_down)
                for r in range(0, t, step)
            ]
        )
    # At LNC=2, chunks of FNZ_CHUNK tokens, the prompt padded to whole chunks (pad rows weigh 0).
    chunk = FNZ_CHUNK if t > ROWS_MAX else -(-t // P) * P
    tp = -(-t // chunk) * chunk  # whole 128-token tiles for the chunk tables
    dv = x.device
    if tp != t:
        x = torch.cat([x, torch.zeros(tp - t, d, dtype=x.dtype, device=dv)])
        comb = torch.cat([comb, torch.zeros(tp - t, el, dtype=comb.dtype, device=dv)])
    mask = (comb != 0).to(torch.float32)
    idx, counts = fnz[n](
        input_tensor=mask,
        col_start_id=torch.zeros(1, dtype=torch.int32, device=dv),
        n_cols=el,
        chunk_size=chunk,
    )
    pad = (tp + torch.arange(tp, device=dv, dtype=torch.int32) % P)[None, :].expand(el, tp)
    idx = torch.where(idx < 0, pad, idx).reshape(el, tp // P, P)
    nch = torch.ceil(counts.to(torch.float32) / P).to(torch.int32).reshape(1, el)
    aff = torch.cat([comb.to(torch.float32), torch.zeros(P, el, device=dv)]).reshape(-1, 1)
    return experts[(n,)](x.to(torch.bfloat16), idx, nch, aff, e_gu, e_down)[:t]


def routed_experts_reference(x: Any, comb: Any, e_gu: Any, e_down: Any) -> Any:
    """What routed_experts computes, in plain torch (any device): each local expert on the rows
    routed to it only, scaled by their weights and summed, in float32 [T, D]."""
    import torch

    t, d = x.shape
    i = e_gu.shape[2] // 2
    out = torch.zeros(t, d, dtype=torch.float32, device=x.device)
    for e in range(comb.shape[1]):
        rows = (comb[:, e] != 0).nonzero().flatten()
        if rows.numel() == 0:
            continue
        g = torch.matmul(x[rows], e_gu[:, e])
        a = torch.nn.functional.gelu(g[:, :i], approximate="tanh") * g[:, i:]
        y = torch.matmul(a.to(x.dtype), e_down[e]).float() * comb[rows, e, None].float()
        out.index_add_(0, rows, y)
    return out
