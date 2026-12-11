"""Routed mixture-of-experts feed-forward for one rank's local experts, as one NKI kernel.

Only routed rows are computed. For each local expert in turn, both physical cores of the LNC
load their half of the expert's intermediate dimension (gate/up columns and down rows) into SBUF
once, then run a dynamic loop over the expert's 128-token chunks: gather the chunk's rows of x
(indirect DMA), transpose them on the PE, gate/up projection, GELU(tanh)(gate) * up, transpose,
down projection over the core's half of I, scale each row by its routing weight, and add the rows
into the core's own output (DMA read-modify-write). The caller adds the two cores' partial sums.

Both cores run the same trip count and meet at a barrier after each chunk, as nkilib's
shard-on-I kernels do. (A first version split the experts between the cores instead; its
dynamic loops hung the core once a loop ran 8 or more chunks.)

Inputs (T tokens, D hidden, I expert intermediate, EL local experts, P = 128, H = I / 2):
  x    [T + P, D] bf16: the tokens, then P zero rows (padding slots point at them).
  idx  [EL, T // P, P] int32: each expert's token ids in order; slot s of a chunk past the
       expert's count holds T + s (a zero row, unique within the chunk).
  nch  [1, EL] int32: each expert's chunk count, ceil(count / P).
  aff  [(T + P) * EL, 1] float32: routing weight of token t for expert e at t * EL + e.
  wgu  [2, EL, D, 2 * H] bf16: core c's gate columns c*H:(c+1)*H, then its up columns.
  wd   [2, EL, H, D] bf16: core c's rows c*H:(c+1)*H of the down projection.
Returns [2 * (T + P), D] float32: core c's partial sums in rows c * (T + P) ...; the caller adds
the two halves and keeps the first T rows.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

try:  # NKI >= 0.8 (Neuron SDK 2.34)
    from nki.lnc import core_barrier
except ImportError:
    core_barrier = nisa.core_barrier

P = 128
PSUM_F = 512


@nki.jit
def routed_experts(x, idx, nch, aff, wgu, wd, barrier: int = 0, unroll: int = 1, prefetch: int = 1):
    TP, D = x.shape
    _, EL, _, H2 = wgu.shape
    H = H2 // 2
    NCH = idx.shape[1]
    KD = D // P
    KH = (H + P - 1) // P
    core = nl.program_id(axis=0)
    out = nl.ndarray((2 * TP, D), dtype=nl.float32, buffer=nl.shared_hbm)
    base = core * TP

    zero = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    for r in range(TP // P):
        nisa.dma_copy(dst=out[base + r * P : base + (r + 1) * P, 0:D], src=zero)

    ident = nl.shared_identity_matrix(P, dtype=nl.bfloat16)
    U = unroll  # chunks per loop iteration; nch counts iterations (ceil(count / (U * P)))
    idx2 = idx.reshape((EL * NCH // U, U * P))

    # Two SBUF slots for the experts' weights: expert e + 1's load is issued before expert e's
    # dynamic loop so the DMA overlaps that loop's compute.
    wgs = [nl.ndarray((P, KD, H2), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    wds = [nl.ndarray((P, KH, D), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]

    def load(e):
        for k in range(KD):
            nisa.dma_copy(dst=wgs[e % 2][0:P, k, 0:H2], src=wgu[core, e, k * P : (k + 1) * P, 0:H2])
        for k in range(KH):
            ksz = min(P, H - k * P)
            nisa.dma_copy(dst=wds[e % 2][0:ksz, k, 0:D], src=wd[core, e, k * P : k * P + ksz, 0:D])

    load(0)
    for e in range(EL):
        if prefetch and e + 1 < EL:
            load(e + 1)
        elif not prefetch and e > 0:
            load(e)
        wg, wdn = wgs[e % 2], wds[e % 2]
        cnt_d = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cnt_d, src=nch[0:1, e : e + 1])
        cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt, src=cnt_d)
        n_iter = nisa.scalar_load(cnt)

        def chunk(j, u, e=e, wg=wg, wdn=wdn):
            tok = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=tok,
                src=idx2.ap(
                    pattern=[[1, P], [1, 1]],
                    offset=e * NCH * P + u * P,
                    scalar_offset=j,
                    indirect_dim=0,
                ),
            )
            xs = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=xs, src=x.ap([[D, P], [1, D]], offset=0, vector_offset=tok, indirect_dim=0)
            )
            addr = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=addr, data=tok, op0=nl.multiply, operand0=EL, op1=nl.add, operand1=e
            )
            af = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=af, src=aff.ap([[1, P], [1, 1]], offset=0, vector_offset=addr, indirect_dim=0)
            )

            xT = nl.ndarray((P, KD, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in range(KD):
                tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=tp, stationary=xs[0:P, k * P : (k + 1) * P], moving=ident, is_transpose=True
                )
                nisa.tensor_copy(dst=xT[0:P, k, 0:P], src=tp)

            h = nl.ndarray((P, H2), dtype=nl.float32, buffer=nl.sbuf)
            for n0 in range(0, H2, PSUM_F):
                nsz = min(PSUM_F, H2 - n0)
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
            nisa.tensor_tensor(dst=m, data1=g, data2=h[0:P, H:H2], op=nl.multiply)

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
                    dst=y[0:P, n0 : n0 + nsz], data=ps2[0:P, 0:nsz], op0=nl.multiply, operand0=af
                )

            rows = out.ap([[D, P], [1, D]], offset=base * D, vector_offset=tok, indirect_dim=0)
            nisa.dma_compute(dst=rows, srcs=[rows, y], reduce_op=nl.add)
            if barrier:
                core_barrier(out, (0, 1))

        def body(j, chunk=chunk):
            for u in range(U):
                chunk(j, u)

        nl.fori_loop(0, n_iter, body)
    return out
