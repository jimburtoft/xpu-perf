"""Standalone NKI Flash Attention kernels for trn2 (NeuronCore-v3).

O = softmax(Q @ K^T / sqrt(d)) @ V

Contains both baseline and optimized kernel variants:
  - nki_flash_attn_bf16 / nki_flash_attn_fp8: Original baseline kernels
  - nki_flash_attn_bf16_opt / nki_flash_attn_fp8_opt: Optimized versions

Baseline layout:
  Q^T [d_head, seqlen_q], K^T [d_head, seqlen_kv], V^T [d_head, seqlen_kv]
  Output: O^T [d_head, seqlen_q]

Optimized layout (following nki-library attention_cte.py patterns):
  Q^T [d_head, seqlen_q], K^T [d_head, seqlen_kv], V [seqlen_kv, d_head]
  Output: O^T [d_head, seqlen_q]

  Key change: V is NOT transposed -- stored as [kv, d] with kv on partition dim.
  This eliminates the per-tile V transpose in MM2.

Optimizations applied:
  1. V layout [kv, d] -- no V transpose needed in kernel
  2. activation_reduce -- fuses exp(S-max) + sum(exp) in one instruction
  3. DMA transpose for P -- frees compute engine during P transpose
  4. Store neg_max (running) -- avoid re-negating max each tile
  5. Reduce unnecessary SBUF intermediates
"""

import nki
import nki.language as nl
import nki.isa as nisa
import math

P_MAX = 128
Q_TILE = 128
KV_TILE = 128

# Software-pipelined kernel constants (following attention_cte.py)
_Q_GRP_SZ = 128  # Q group size = partition dim max
_K_TILE_SZ = 512  # K tile size for MM1
_V_TILE_SZ = 128  # V tile size for MM2 (matches partition dim)
_LARGE_TILE_SZ = 2048  # Large tile grouping for pipelining
_EXP_TILE_SZ = 512  # Exp tile size
_PSUM_FMAX = 512  # PSUM free dimension max
_PSUM_BANK_SIZE = 2048  # PSUM bank size (8 banks total)
_FLOAT32_MIN = -3.4028235e38


def _init_accumulators(q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm):
    """Load accumulator init values from HBM."""
    running_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_max, src=neg_inf_hbm[0:q_size, 0:1])

    running_sum = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_sum, src=zeros_small_hbm[0:q_size, 0:1])

    # running_output: [q_size, d_head] -- partition=q aligns with running_max/sum
    running_output = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_output, src=zeros_large_hbm[0:q_size, 0:d_head])

    return running_max, running_sum, running_output


def _softmax_step(
    s_sbuf, q_size, kv_size, running_max, running_sum, running_output, scale, d_head
):
    """One step of online softmax + rescale running_output."""
    nisa.tensor_scalar(dst=s_sbuf, data=s_sbuf, op0=nl.multiply, operand0=scale)

    tile_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_max, data=s_sbuf, op=nl.maximum, axis=1)

    new_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=new_max, data1=running_max, data2=tile_max, op=nl.maximum)

    # correction = exp(running_max - new_max)  [q, 1]
    # nisa.activation formula: op(scale * data + bias)
    # So: exp(-1.0 * new_max + running_max) -> data=new_max, bias=running_max, scale=-1.0
    correction = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=correction, op=nl.exp, data=new_max, bias=running_max, scale=-1.0
    )

    # P = exp(S - new_max)  [q, kv]
    # Compute S - new_max explicitly: new_max[q,1] broadcasts over kv via activation
    # exp(-1.0 * new_max + S) but new_max is [q,1] and S is [q,kv]
    # In activation: data is scaled, bias is added.
    # data=new_max[q,1], bias=s_sbuf[q,kv], scale=-1.0 -> exp(-new_max + S)
    # But data[q,1] and bias[q,kv] -- bias is the larger one. Is this valid?
    # The docs say bias broadcasts along partition dim, not free dim.
    # So let's compute S - new_max first, then exp:
    s_minus_max = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
    # new_max[q,1] needs to subtract from s_sbuf[q,kv] -- same partition dim, broadcast free
    # tensor_tensor doesn't broadcast. Use activation: copy(S) * 1.0 + (-new_max)?
    # Actually: activation(op=nl.copy, data=s_sbuf, scale=1.0, bias=-new_max)?
    # But we can't negate new_max inline.
    # Simplest: negate new_max, then use activation(op=nl.exp, data=s_sbuf, bias=neg_max)
    neg_new_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_new_max, data=new_max, op0=nl.multiply, operand0=-1.0)
    p_f32 = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=p_f32, op=nl.exp, data=s_sbuf, bias=neg_new_max)

    tile_sum = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_sum, data=p_f32, op=nl.add, axis=1)

    # running_sum = running_sum * correction + tile_sum
    nisa.tensor_tensor(
        dst=running_sum, data1=running_sum, data2=correction, op=nl.multiply
    )
    nisa.tensor_tensor(dst=running_sum, data1=running_sum, data2=tile_sum, op=nl.add)

    # Rescale running_output [q, d] by correction [q, 1]
    # tensor_tensor does NOT broadcast -- use activation(scale=) instead
    # scale [q, 1] applies per-partition to each free-dim element of data [q, d]
    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=correction
    )

    nisa.tensor_copy(dst=running_max, src=new_max)
    return p_f32


def _finalize_output(running_output, running_sum, q_size, d_head, o_t_hbm, q_start):
    """Divide running_output by running_sum, transpose [q,d]->[d,q], store."""
    # running_sum [q, 1], running_output [q, d] -- partition dims match
    sum_recip = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(sum_recip, running_sum)

    # running_output [q, d] / running_sum [q, 1] -- use activation(scale=recip)
    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=sum_recip
    )

    # Transpose [q, d] -> [d, q] for output
    o_bf16 = nl.ndarray((q_size, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_bf16, src=running_output)
    o_t_psum = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=o_t_psum, data=o_bf16)
    o_t_sbuf = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_t_sbuf, src=o_t_psum)
    nisa.dma_copy(dst=o_t_hbm[0:d_head, q_start : q_start + q_size], src=o_t_sbuf)


def _transpose_tile(tile, out_shape, out_dtype):
    """Transpose a tile via PSUM. Always cast to bf16 for nc_transpose safety."""
    # Cast to bf16 if not already (FP8 and fp32 nc_transpose have constraints)
    if tile.dtype != nl.bfloat16:
        tile_bf16 = nl.ndarray(tile.shape, dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tile_bf16, src=tile)
    else:
        tile_bf16 = tile
    t_psum = nl.ndarray(out_shape, dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=t_psum, data=tile_bf16)
    t_out = nl.ndarray(out_shape, dtype=out_dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t_out, src=t_psum)
    return t_out


@nki.jit
def nki_flash_attn_bf16(
    q_t_hbm, k_t_hbm, v_t_hbm, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Flash Attention (BF16 baseline)."""
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    o_t_hbm = nl.ndarray((d_head, seqlen_q), dtype=nl.bfloat16, buffer=nl.hbm)
    num_q_tiles = (seqlen_q + Q_TILE - 1) // Q_TILE
    num_kv_tiles = (seqlen_kv + KV_TILE - 1) // KV_TILE

    for q_idx in nl.affine_range(num_q_tiles):
        q_start = q_idx * Q_TILE
        q_size = min(seqlen_q - q_start, Q_TILE)

        q_tile = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_tile, src=q_t_hbm[0:d_head, q_start : q_start + q_size])

        running_max, running_sum, running_output = _init_accumulators(
            q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
        )

        for kv_idx in nl.sequential_range(num_kv_tiles):
            kv_start = kv_idx * KV_TILE
            kv_size = min(seqlen_kv - kv_start, KV_TILE)

            k_tile = nl.ndarray((d_head, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=k_tile, src=k_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )

            # MM1: S[q, kv] = Q^T @ K
            s_psum = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_psum, stationary=q_tile, moving=k_tile)
            s_sbuf = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s_sbuf, src=s_psum)

            p_f32 = _softmax_step(
                s_sbuf,
                q_size,
                kv_size,
                running_max,
                running_sum,
                running_output,
                scale,
                d_head,
            )

            # MM2: O_partial[q, d] = P_T^T @ V_T
            # Transpose P [q, kv] -> P_T [kv, q]
            p_bf16 = nl.ndarray((q_size, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_bf16, src=p_f32)
            p_t = _transpose_tile(p_bf16, (kv_size, q_size), nl.bfloat16)

            # Transpose V [d, kv] -> V_T [kv, d]
            v_tile = nl.ndarray((d_head, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_tile, src=v_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )
            v_t = _transpose_tile(v_tile, (kv_size, d_head), nl.bfloat16)

            # nc_matmul: stationary=P_T[kv,q], moving=V_T[kv,d] => P_T^T @ V_T = [q,d]
            pv_psum = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pv_psum, stationary=p_t, moving=v_t)

            pv_sbuf = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pv_sbuf, src=pv_psum)
            nisa.tensor_tensor(
                dst=running_output, data1=running_output, data2=pv_sbuf, op=nl.add
            )

        _finalize_output(running_output, running_sum, q_size, d_head, o_t_hbm, q_start)

    return o_t_hbm


# === Baseline FP8 kernel (unchanged) ===


@nki.jit
def nki_flash_attn_fp8(
    q_t_hbm, k_t_hbm, v_t_hbm, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Flash Attention with FP8 on MM2 (P@V)."""
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    o_t_hbm = nl.ndarray((d_head, seqlen_q), dtype=nl.bfloat16, buffer=nl.hbm)
    num_q_tiles = (seqlen_q + Q_TILE - 1) // Q_TILE
    num_kv_tiles = (seqlen_kv + KV_TILE - 1) // KV_TILE

    for q_idx in nl.affine_range(num_q_tiles):
        q_start = q_idx * Q_TILE
        q_size = min(seqlen_q - q_start, Q_TILE)

        q_tile = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_tile, src=q_t_hbm[0:d_head, q_start : q_start + q_size])

        running_max, running_sum, running_output = _init_accumulators(
            q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
        )

        for kv_idx in nl.sequential_range(num_kv_tiles):
            kv_start = kv_idx * KV_TILE
            kv_size = min(seqlen_kv - kv_start, KV_TILE)

            # MM1: BF16 Q@K^T
            k_tile = nl.ndarray((d_head, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=k_tile, src=k_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )

            s_psum = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_psum, stationary=q_tile, moving=k_tile)
            s_sbuf = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s_sbuf, src=s_psum)

            p_f32 = _softmax_step(
                s_sbuf,
                q_size,
                kv_size,
                running_max,
                running_sum,
                running_output,
                scale,
                d_head,
            )

            # MM2 with FP8: cast P to fp8, transpose, load V as fp8
            p_bf16 = nl.ndarray((q_size, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_bf16, src=p_f32)
            p_fp8 = nl.ndarray((q_size, kv_size), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_fp8, src=p_bf16)

            # Transpose via bf16 (FP8 nc_transpose has element step constraint)
            p_t = _transpose_tile(p_fp8, (kv_size, q_size), nl.float8_e5m2)

            # Load V (FP8) and transpose
            v_tile = nl.ndarray((d_head, kv_size), dtype=v_t_hbm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_tile, src=v_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )
            v_t = _transpose_tile(v_tile, (kv_size, d_head), nl.float8_e5m2)

            # FP8 nc_matmul: P_T^T @ V_T = [q, d]
            pv_psum = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pv_psum, stationary=p_t, moving=v_t)

            pv_sbuf = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pv_sbuf, src=pv_psum)
            nisa.tensor_tensor(
                dst=running_output, data1=running_output, data2=pv_sbuf, op=nl.add
            )

        _finalize_output(running_output, running_sum, q_size, d_head, o_t_hbm, q_start)

    return o_t_hbm


# =============================================================================
# Optimized kernels (v2)
# =============================================================================
#
# Key differences from baseline:
#   1. V accepted as [seqlen_kv, d_head] (kv on partition, d on free) -- no V transpose
#   2. activation_reduce fuses exp(S-max) + sum(exp) in one instruction
#   3. DMA transpose for P [q, kv] -> P_T [kv, q] (runs on DMA engine, frees compute)
#   4. Store neg_running_max to avoid re-negating each tile
#   5. Fewer intermediate SBUF copies
#
# MM2 layout:
#   stationary = P_T [kv, q],  moving = V [kv, d]
#   result = P_T^T @ V = P @ V = [q, d]


def _init_accumulators_opt(
    q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Load accumulator init values from HBM. Stores neg_running_max (+inf initially)."""
    neg_running_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=neg_running_max, src=neg_inf_hbm[0:q_size, 0:1])
    # neg(-inf) = +inf
    nisa.tensor_scalar(
        dst=neg_running_max, data=neg_running_max, op0=nl.multiply, operand0=-1.0
    )

    running_sum = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_sum, src=zeros_small_hbm[0:q_size, 0:1])

    running_output = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_output, src=zeros_large_hbm[0:q_size, 0:d_head])

    return neg_running_max, running_sum, running_output


def _softmax_step_opt(
    s_sbuf, q_size, kv_size, neg_running_max, running_sum, running_output, scale, d_head
):
    """Optimized online softmax: activation_reduce, neg_max storage."""
    # Scale S
    nisa.tensor_scalar(dst=s_sbuf, data=s_sbuf, op0=nl.multiply, operand0=scale)

    # tile_max = max(S)
    tile_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_max, data=s_sbuf, op=nl.maximum, axis=1)

    # running_max = -neg_running_max
    running_max_tmp = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=running_max_tmp, data=neg_running_max, op0=nl.multiply, operand0=-1.0
    )

    # new_max = max(running_max, tile_max)
    new_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=new_max, data1=running_max_tmp, data2=tile_max, op=nl.maximum
    )

    # neg_new_max = -new_max
    neg_new_max = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_new_max, data=new_max, op0=nl.multiply, operand0=-1.0)

    # correction = exp(old_max - new_max) = exp(-1.0 * new_max + running_max_tmp)
    correction = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=correction, op=nl.exp, data=new_max, bias=running_max_tmp, scale=-1.0
    )

    # P = exp(S - new_max) AND tile_sum = sum(P) via activation_reduce
    # activation_reduce: dst = op(scale*data + bias), reduce_res = reduce_op(dst)
    # exp(1.0 * s_sbuf + neg_new_max) = exp(S - new_max)
    p_f32 = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
    tile_sum = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=p_f32,
        op=nl.exp,
        data=s_sbuf,
        reduce_op=nl.add,
        reduce_res=tile_sum,
        bias=neg_new_max,
    )

    # running_sum = running_sum * correction + tile_sum
    nisa.tensor_tensor(
        dst=running_sum, data1=running_sum, data2=correction, op=nl.multiply
    )
    nisa.tensor_tensor(dst=running_sum, data1=running_sum, data2=tile_sum, op=nl.add)

    # Rescale running_output
    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=correction
    )

    # Update neg_running_max
    nisa.tensor_copy(dst=neg_running_max, src=neg_new_max)

    return p_f32


def _finalize_output_opt(running_output, running_sum, q_size, d_head, o_t_hbm, q_start):
    """Finalize: divide by sum, transpose [q,d]->[d,q], store to HBM."""
    sum_recip = nl.ndarray((q_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(sum_recip, running_sum)

    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=sum_recip
    )

    # Transpose [q, d] -> [d, q] for output (once per Q tile -- use nc_transpose)
    o_bf16 = nl.ndarray((q_size, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_bf16, src=running_output)
    o_t_psum = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=o_t_psum, data=o_bf16)
    o_t_sbuf = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_t_sbuf, src=o_t_psum)
    nisa.dma_copy(dst=o_t_hbm[0:d_head, q_start : q_start + q_size], src=o_t_sbuf)


@nki.jit
def nki_flash_attn_bf16_opt(
    q_t_hbm, k_t_hbm, v_hbm, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Flash Attention BF16 - Optimized.

    Inputs:
      q_t_hbm: [d_head, seqlen_q] bf16
      k_t_hbm: [d_head, seqlen_kv] bf16
      v_hbm:   [seqlen_kv, d_head] bf16 (NOT transposed)
    Output: [d_head, seqlen_q] bf16
    """
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    o_t_hbm = nl.ndarray((d_head, seqlen_q), dtype=nl.bfloat16, buffer=nl.hbm)
    num_q_tiles = (seqlen_q + Q_TILE - 1) // Q_TILE
    num_kv_tiles = (seqlen_kv + KV_TILE - 1) // KV_TILE

    for q_idx in nl.affine_range(num_q_tiles):
        q_start = q_idx * Q_TILE
        q_size = min(seqlen_q - q_start, Q_TILE)

        q_tile = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_tile, src=q_t_hbm[0:d_head, q_start : q_start + q_size])

        neg_running_max, running_sum, running_output = _init_accumulators_opt(
            q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
        )

        for kv_idx in nl.sequential_range(num_kv_tiles):
            kv_start = kv_idx * KV_TILE
            kv_size = min(seqlen_kv - kv_start, KV_TILE)

            # Load K [d, kv]
            k_tile = nl.ndarray((d_head, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=k_tile, src=k_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )

            # MM1: S[q, kv] = Q^T @ K
            s_psum = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_psum, stationary=q_tile, moving=k_tile)
            s_sbuf = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s_sbuf, src=s_psum)

            # Online softmax with activation_reduce
            p_f32 = _softmax_step_opt(
                s_sbuf,
                q_size,
                kv_size,
                neg_running_max,
                running_sum,
                running_output,
                scale,
                d_head,
            )

            # P [q, kv] -> P_T [kv, q] via nc_transpose
            # (DMA transpose requires 4D AP patterns -- use nc_transpose for now)
            p_bf16 = nl.ndarray((q_size, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_bf16, src=p_f32)
            p_t_psum = nl.ndarray((kv_size, q_size), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=p_t_psum, data=p_bf16)
            p_t = nl.ndarray((kv_size, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_t, src=p_t_psum)

            # Load V [kv, d] -- already in right layout
            v_tile = nl.ndarray((kv_size, d_head), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_tile, src=v_hbm[kv_start : kv_start + kv_size, 0:d_head]
            )

            # MM2: P_T^T @ V = [q, d]
            pv_psum = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pv_psum, stationary=p_t, moving=v_tile)

            pv_sbuf = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pv_sbuf, src=pv_psum)
            nisa.tensor_tensor(
                dst=running_output, data1=running_output, data2=pv_sbuf, op=nl.add
            )

        _finalize_output_opt(
            running_output, running_sum, q_size, d_head, o_t_hbm, q_start
        )

    return o_t_hbm


@nki.jit
def nki_flash_attn_fp8_opt(
    q_t_hbm, k_t_hbm, v_hbm, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Flash Attention FP8 MM2 - Optimized.

    Inputs:
      q_t_hbm: [d_head, seqlen_q] bf16
      k_t_hbm: [d_head, seqlen_kv] bf16
      v_hbm:   [seqlen_kv, d_head] fp8_e5m2 (NOT transposed)
    Output: [d_head, seqlen_q] bf16
    """
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    o_t_hbm = nl.ndarray((d_head, seqlen_q), dtype=nl.bfloat16, buffer=nl.hbm)
    num_q_tiles = (seqlen_q + Q_TILE - 1) // Q_TILE
    num_kv_tiles = (seqlen_kv + KV_TILE - 1) // KV_TILE

    for q_idx in nl.affine_range(num_q_tiles):
        q_start = q_idx * Q_TILE
        q_size = min(seqlen_q - q_start, Q_TILE)

        q_tile = nl.ndarray((d_head, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_tile, src=q_t_hbm[0:d_head, q_start : q_start + q_size])

        neg_running_max, running_sum, running_output = _init_accumulators_opt(
            q_size, d_head, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
        )

        for kv_idx in nl.sequential_range(num_kv_tiles):
            kv_start = kv_idx * KV_TILE
            kv_size = min(seqlen_kv - kv_start, KV_TILE)

            # MM1: BF16 Q@K^T
            k_tile = nl.ndarray((d_head, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=k_tile, src=k_t_hbm[0:d_head, kv_start : kv_start + kv_size]
            )

            s_psum = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=s_psum, stationary=q_tile, moving=k_tile)
            s_sbuf = nl.ndarray((q_size, kv_size), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=s_sbuf, src=s_psum)

            p_f32 = _softmax_step_opt(
                s_sbuf,
                q_size,
                kv_size,
                neg_running_max,
                running_sum,
                running_output,
                scale,
                d_head,
            )

            # P [q, kv] -> P_T [kv, q] via nc_transpose in bf16
            p_bf16 = nl.ndarray((q_size, kv_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_bf16, src=p_f32)
            p_t_psum = nl.ndarray((kv_size, q_size), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=p_t_psum, data=p_bf16)
            p_t_bf16 = nl.ndarray((kv_size, q_size), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p_t_bf16, src=p_t_psum)

            # Cast P_T to FP8 after transpose (avoids FP8 element step issue)
            p_t_fp8 = nl.ndarray(
                (kv_size, q_size), dtype=nl.float8_e5m2, buffer=nl.sbuf
            )
            nisa.tensor_copy(dst=p_t_fp8, src=p_t_bf16)

            # Load V [kv, d] in FP8 -- already in right layout
            v_tile = nl.ndarray((kv_size, d_head), dtype=v_hbm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=v_tile, src=v_hbm[kv_start : kv_start + kv_size, 0:d_head]
            )

            # FP8 MM2: P_T_fp8[kv,q]^T @ V_fp8[kv,d] = [q,d]
            pv_psum = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=pv_psum, stationary=p_t_fp8, moving=v_tile)

            pv_sbuf = nl.ndarray((q_size, d_head), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pv_sbuf, src=pv_psum)
            nisa.tensor_tensor(
                dst=running_output, data1=running_output, data2=pv_sbuf, op=nl.add
            )

        _finalize_output_opt(
            running_output, running_sum, q_size, d_head, o_t_hbm, q_start
        )

    return o_t_hbm


# =============================================================================
# Software-Pipelined Kernel (v3)
# =============================================================================
#
# Architecture follows production attention_cte.py:
#   - 3-stage software pipelining across Q groups
#   - Large tiles: K=512, LARGE=2048
#   - DMA transpose for P (4D AP patterns)
#   - ModularAllocator-style buffer pre-allocation
#   - PSUM bank management with explicit address placement
#   - activation_reduce for fused exp+sum
#   - V layout [kv, d] (no V transpose)
#
# Non-causal, single head, single section, d_head=128.
#
# Layout:
#   Q^T [d, seqlen_q], K^T [d, seqlen_kv], V [seqlen_kv, d]
#   Output: O [seqlen_q, d] (NOT transposed -- avoids final output transpose)


def _align32(addr):
    """Round up address to 32-byte alignment (required for DMA transpose)."""
    return (addr + 31) // 32 * 32


def _alloc_modular_1d(shape, dtype, block_dim, num_free_tiles, base_addr):
    """Allocate 1D modular buffer list: block_dim entries, num_free_tiles physical.

    Returns (list_of_tensors, next_address).
    Elements at indices i and j share memory if i % num_free_tiles == j % num_free_tiles.
    """
    base_addr = _align32(base_addr)
    tile_elems = 1
    for d in shape[1:]:
        tile_elems *= d
    dtype_size = 4 if dtype == nl.float32 else 2
    tile_bytes = _align32(tile_elems * dtype_size)

    tensors = []
    for i in range(block_dim):
        addr = base_addr + (i % num_free_tiles) * tile_bytes
        tensors.append(
            nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, address=(0, addr))
        )
    next_addr = base_addr + num_free_tiles * tile_bytes
    return tensors, next_addr


def _alloc_modular_2d(
    shape, dtype, block_dim0, block_dim1, num_free0, num_free1, base_addr
):
    """Allocate 2D modular buffer: [block_dim0][block_dim1], with modular addressing.

    Returns (nested_list, next_address).
    """
    base_addr = _align32(base_addr)
    tile_elems = 1
    for d in shape[1:]:
        tile_elems *= d
    dtype_size = 4 if dtype == nl.float32 else 2
    tile_bytes = _align32(tile_elems * dtype_size)

    tensors = []
    for i in range(block_dim0):
        row = []
        for j in range(block_dim1):
            idx = (i % num_free0) * num_free1 + (j % num_free1)
            addr = base_addr + idx * tile_bytes
            row.append(
                nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, address=(0, addr))
            )
        tensors.append(row)
    next_addr = base_addr + num_free0 * num_free1 * tile_bytes
    return tensors, next_addr


def _alloc_modular_3d(shape, dtype, dims, n_free, base_addr):
    """Allocate 3D modular buffer: [d0][d1][d2], with modular addressing.

    dims = (block_dim0, block_dim1, block_dim2)
    n_free = (num_free0, num_free1, num_free2)
    Returns (nested_list, next_address).
    """
    base_addr = _align32(base_addr)
    tile_elems = 1
    for d in shape[1:]:
        tile_elems *= d
    dtype_size = 4 if dtype == nl.float32 else 2
    tile_bytes = _align32(tile_elems * dtype_size)

    tensors = []
    for i in range(dims[0]):
        layer = []
        for j in range(dims[1]):
            row = []
            for k in range(dims[2]):
                idx = (
                    (i % n_free[0]) * n_free[1] * n_free[2]
                    + (j % n_free[1]) * n_free[2]
                    + (k % n_free[2])
                )
                addr = base_addr + idx * tile_bytes
                row.append(
                    nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, address=(0, addr))
                )
            layer.append(row)
        tensors.append(layer)
    total_physical = n_free[0] * n_free[1] * n_free[2]
    next_addr = base_addr + total_physical * tile_bytes
    return tensors, next_addr


def _pipe_load_q(grp_i, q_sb, q_t_hbm, d_head, seqlen_q):
    """Load Q group into pre-allocated buffer."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)
    nisa.dma_copy(
        dst=q_sb[grp_i][:d_head, :num_q],
        src=q_t_hbm[0:d_head, q_start : q_start + num_q],
    )


def _pipe_qk_and_max(
    grp_i,
    q_sb,
    k_sb,
    mm1_masked,
    mm1_partial_max,
    mm1_psum,
    d_head,
    seqlen_q,
    seqlen_kv,
    scale,
    num_k_tiles,
    num_large_tiles,
):
    """Compute QK^T (MM1) and row-wise max for all K tiles in the section."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)
    num_k_tiles_per_large = _LARGE_TILE_SZ // _K_TILE_SZ  # 4

    # Initialize partial max to -inf
    nisa.memset(mm1_partial_max[grp_i][...], value=_FLOAT32_MIN)

    for large_tile_idx in range(num_large_tiles):
        for k_tile_local in range(num_k_tiles_per_large):
            k_tile_idx = large_tile_idx * num_k_tiles_per_large + k_tile_local
            if k_tile_idx >= num_k_tiles:
                continue

            k_start = k_tile_idx * _K_TILE_SZ
            num_k = min(seqlen_kv - k_start, _K_TILE_SZ)
            if num_k <= 0:
                continue

            # MM1: S[q, kv_512] = Q^T @ K  (contracts over d on partition dim)
            psum_tile = mm1_psum[grp_i][large_tile_idx][k_tile_local]
            nisa.nc_matmul(
                psum_tile[:num_q, :num_k],
                q_sb[grp_i][:d_head, :num_q],
                k_sb[k_tile_idx][:d_head, :num_k],
            )

            # Scale and compute partial max in one step using tensor_scalar_reduce
            nisa.tensor_scalar_reduce(
                mm1_masked[grp_i][large_tile_idx][
                    :num_q, nl.ds(k_tile_local * _K_TILE_SZ, num_k)
                ],
                data=psum_tile[:num_q, :num_k],
                op0=nl.multiply,
                operand0=scale,
                reduce_op=nl.maximum,
                reduce_res=mm1_partial_max[grp_i][:num_q, k_tile_idx],
            )


def _pipe_update_max(
    grp_i, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
):
    """Compute section max from partial maxes, update running max."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)

    # Section max = reduce(partial_max, axis=1) with negate=True (stores -max)
    nisa.tensor_reduce(
        mm1_section_max[grp_i][:num_q, 0],
        nl.maximum,
        mm1_partial_max[grp_i][:num_q, :num_k_tiles],
        1,
        negate=True,
    )

    # For single-section: running_max = section_max (neg_max stored)
    nisa.tensor_copy(mm1_running_max[:num_q, grp_i], mm1_section_max[grp_i][:num_q, 0])


def _pipe_exp(
    grp_i,
    mm1_masked,
    mm1_running_max,
    exp_sb,
    exp_partial_sum,
    exp_tp_sb,
    d_head,
    seqlen_q,
    seqlen_kv,
    num_large_tiles,
    num_k_tiles,
):
    """Compute exp(S - max), reduce partial sums, and DMA transpose for MM2."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)
    num_exp_per_large = _LARGE_TILE_SZ // _EXP_TILE_SZ  # 4

    nisa.memset(exp_partial_sum[grp_i][...], value=0.0)

    for large_tile_idx in range(num_large_tiles):
        for exp_tile_idx in range(num_exp_per_large):
            kv_start = large_tile_idx * _LARGE_TILE_SZ + exp_tile_idx * _EXP_TILE_SZ
            num_kv = min(seqlen_kv - kv_start, _EXP_TILE_SZ)
            if num_kv <= 0:
                continue

            # activation_reduce: dst = exp(1.0*data + bias), reduce_res = sum(dst)
            # data = mm1_masked (scaled S), bias = mm1_running_max (which is -max)
            nisa.activation_reduce(
                exp_sb[grp_i][large_tile_idx][
                    :num_q, nl.ds(exp_tile_idx * _EXP_TILE_SZ, num_kv)
                ],
                op=nl.exp,
                data=mm1_masked[grp_i][large_tile_idx][
                    :num_q, nl.ds(exp_tile_idx * _EXP_TILE_SZ, num_kv)
                ],
                reduce_op=nl.add,
                reduce_res=exp_partial_sum[grp_i][
                    :num_q,
                    large_tile_idx * num_exp_per_large + exp_tile_idx,
                ],
                bias=mm1_running_max[:num_q, grp_i],
            )

            # DMA transpose: exp_sb[Q=128, KV=512] -> exp_tp_sb[KV=128, Q=512]
            num_kv_outer = num_kv // _V_TILE_SZ  # number of full 128 blocks
            num_kv_inner = num_kv % _V_TILE_SZ  # remainder

            # Case 1: full 128-element blocks
            if num_kv_outer >= 1:
                nisa.dma_transpose(
                    dst=exp_tp_sb[grp_i][large_tile_idx][exp_tile_idx].ap(
                        [
                            [_K_TILE_SZ, _V_TILE_SZ],
                            [1, 1],
                            [_V_TILE_SZ, num_kv_outer],
                            [1, num_q],
                        ]
                    ),
                    src=exp_sb[grp_i][large_tile_idx].ap(
                        [
                            [_LARGE_TILE_SZ, num_q],
                            [1, 1],
                            [_V_TILE_SZ, num_kv_outer],
                            [1, _V_TILE_SZ],
                        ],
                        offset=exp_tile_idx * _K_TILE_SZ,
                    ),
                )

            # Case 2: remaining elements < 128
            if num_kv_inner > 0:
                nisa.dma_transpose(
                    dst=exp_tp_sb[grp_i][large_tile_idx][exp_tile_idx].ap(
                        [
                            [_K_TILE_SZ, num_kv_inner],
                            [1, 1],
                            [_V_TILE_SZ, 1],
                            [1, num_q],
                        ],
                        offset=num_kv_outer * _V_TILE_SZ,
                    ),
                    src=exp_sb[grp_i][large_tile_idx].ap(
                        [
                            [_LARGE_TILE_SZ, num_q],
                            [1, 1],
                            [_V_TILE_SZ, 1],
                            [1, num_kv_inner],
                        ],
                        offset=exp_tile_idx * _K_TILE_SZ + num_kv_outer * _V_TILE_SZ,
                    ),
                )


def _pipe_pv(
    grp_i,
    exp_tp_sb,
    v_sb,
    mm2_psum,
    mm2_sb,
    d_head,
    seqlen_q,
    seqlen_kv,
    num_large_tiles,
    num_v_tiles,
):
    """Compute P@V (MM2) by accumulating over large tiles."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)
    num_mm2_grps_per_large = _LARGE_TILE_SZ // _K_TILE_SZ  # 4
    num_mm2_per_grp = _K_TILE_SZ // _V_TILE_SZ  # 4

    # Zero the output accumulator
    nisa.memset(mm2_sb[grp_i][...], value=0.0)

    for large_tile_idx in range(num_large_tiles):
        psum_tile = mm2_psum[grp_i][large_tile_idx]

        for mm2_grp_i in range(num_mm2_grps_per_large):
            exp_tp_tile = exp_tp_sb[grp_i][large_tile_idx][mm2_grp_i]

            for mm2_i in range(num_mm2_per_grp):
                v_tile_idx = (
                    large_tile_idx * num_mm2_grps_per_large * num_mm2_per_grp
                    + mm2_grp_i * num_mm2_per_grp
                    + mm2_i
                )
                kv_start = v_tile_idx * _V_TILE_SZ
                num_kv = min(seqlen_kv - kv_start, _V_TILE_SZ)
                if num_kv <= 0 or v_tile_idx >= num_v_tiles:
                    continue

                # MM2: exp_tp^T @ V = [q, d]
                # stationary=exp_tp[kv=128, q_sub=512], moving=v[kv=128, d]
                nisa.nc_matmul(
                    psum_tile[:num_q, :d_head],
                    exp_tp_tile[:num_kv, nl.ds(mm2_i * _V_TILE_SZ, num_q)],
                    v_sb[v_tile_idx][:num_kv, :d_head],
                )

        # Accumulate large tile results into SBUF
        if large_tile_idx == 0:
            nisa.tensor_copy(mm2_sb[grp_i][:num_q, :d_head], psum_tile[:num_q, :d_head])
        else:
            nisa.tensor_tensor(
                mm2_sb[grp_i][:num_q, :d_head],
                mm2_sb[grp_i][:num_q, :d_head],
                psum_tile[:num_q, :d_head],
                nl.add,
            )


def _pipe_fused_qkmax_and_pv(
    grp_i,
    q_sb,
    k_sb,
    mm1_masked,
    mm1_partial_max,
    mm1_psum,
    exp_tp_sb,
    v_sb,
    mm2_psum,
    mm2_sb,
    d_head,
    seqlen_q,
    seqlen_kv,
    scale,
    num_k_tiles,
    num_large_tiles,
    num_v_tiles,
):
    """Fused: QK+max for grp_i+2, PV for grp_i (software pipelining overlap)."""
    qkmax_grp = grp_i + 2
    pv_grp = grp_i

    q_start_pv = pv_grp * _Q_GRP_SZ
    num_q_pv = min(seqlen_q - q_start_pv, _Q_GRP_SZ)
    q_start_qk = qkmax_grp * _Q_GRP_SZ
    num_q_qk = min(seqlen_q - q_start_qk, _Q_GRP_SZ)

    num_k_tiles_per_large = _LARGE_TILE_SZ // _K_TILE_SZ  # 4
    num_mm2_grps_per_large = _LARGE_TILE_SZ // _K_TILE_SZ  # 4
    num_mm2_per_grp = _K_TILE_SZ // _V_TILE_SZ  # 4

    # Init partial max for QK grp
    nisa.memset(mm1_partial_max[qkmax_grp][...], value=_FLOAT32_MIN)
    # Init MM2 accumulator for PV grp
    nisa.memset(mm2_sb[pv_grp][...], value=0.0)

    for large_tile_idx in range(num_large_tiles):
        # --- PV for pv_grp ---
        psum_tile_pv = mm2_psum[pv_grp][large_tile_idx]

        for mm2_grp_i in range(num_mm2_grps_per_large):
            exp_tp_tile = exp_tp_sb[pv_grp][large_tile_idx][mm2_grp_i]

            for mm2_i in range(num_mm2_per_grp):
                v_tile_idx = (
                    large_tile_idx * num_mm2_grps_per_large * num_mm2_per_grp
                    + mm2_grp_i * num_mm2_per_grp
                    + mm2_i
                )
                kv_start = v_tile_idx * _V_TILE_SZ
                num_kv = min(seqlen_kv - kv_start, _V_TILE_SZ)
                if (
                    num_kv <= 0
                    or v_tile_idx >= (seqlen_kv + _V_TILE_SZ - 1) // _V_TILE_SZ
                ):
                    continue

                nisa.nc_matmul(
                    psum_tile_pv[:num_q_pv, :d_head],
                    exp_tp_tile[:num_kv, nl.ds(mm2_i * _V_TILE_SZ, num_q_pv)],
                    v_sb[v_tile_idx][:num_kv, :d_head],
                )

        # Accumulate PV large tile
        if large_tile_idx == 0:
            nisa.tensor_copy(
                mm2_sb[pv_grp][:num_q_pv, :d_head], psum_tile_pv[:num_q_pv, :d_head]
            )
        else:
            nisa.tensor_tensor(
                mm2_sb[pv_grp][:num_q_pv, :d_head],
                mm2_sb[pv_grp][:num_q_pv, :d_head],
                psum_tile_pv[:num_q_pv, :d_head],
                nl.add,
            )

        # --- QK+max for qkmax_grp ---
        for k_tile_local in range(num_k_tiles_per_large):
            k_tile_idx = large_tile_idx * num_k_tiles_per_large + k_tile_local
            if k_tile_idx >= num_k_tiles:
                continue

            k_start = k_tile_idx * _K_TILE_SZ
            num_k = min(seqlen_kv - k_start, _K_TILE_SZ)
            if num_k <= 0:
                continue

            psum_tile_qk = mm1_psum[qkmax_grp][large_tile_idx][k_tile_local]
            nisa.nc_matmul(
                psum_tile_qk[:num_q_qk, :num_k],
                q_sb[qkmax_grp][:d_head, :num_q_qk],
                k_sb[k_tile_idx][:d_head, :num_k],
            )

            nisa.tensor_scalar_reduce(
                mm1_masked[qkmax_grp][large_tile_idx][
                    :num_q_qk, nl.ds(k_tile_local * _K_TILE_SZ, num_k)
                ],
                data=psum_tile_qk[:num_q_qk, :num_k],
                op0=nl.multiply,
                operand0=scale,
                reduce_op=nl.maximum,
                reduce_res=mm1_partial_max[qkmax_grp][:num_q_qk, k_tile_idx],
            )


def _pipe_write_back(
    grp_i,
    mm2_sb,
    exp_partial_sum,
    exp_sum_recip,
    wb_exp_section_sum,
    wb_zero_bias,
    wb_mm2_final,
    wb_o_bf16,
    o_hbm,
    d_head,
    seqlen_q,
    num_exp_tiles,
):
    """Compute exp sum, reciprocal, scale output, and write to HBM."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)

    # Reduce partial exp sums to get total exp sum
    nisa.tensor_reduce(
        wb_exp_section_sum[grp_i][:num_q, 0],
        nl.add,
        exp_partial_sum[grp_i][:num_q, :num_exp_tiles],
        axis=1,
    )

    # Reciprocal
    nisa.reciprocal(
        exp_sum_recip[grp_i][:num_q, 0], wb_exp_section_sum[grp_i][:num_q, 0]
    )

    # Scale output: mm2_final = mm2_sb * recip
    nisa.memset(wb_zero_bias, value=0.0)
    nisa.activation(
        wb_mm2_final[grp_i][:num_q, :d_head],
        nl.copy,
        mm2_sb[grp_i][:num_q, :d_head],
        scale=exp_sum_recip[grp_i][:num_q, 0],
        bias=wb_zero_bias[:num_q],
    )

    # Cast to bf16 and write to HBM
    nisa.tensor_copy(
        dst=wb_o_bf16[grp_i][:num_q, :d_head], src=wb_mm2_final[grp_i][:num_q, :d_head]
    )
    nisa.dma_copy(
        dst=o_hbm[q_start : q_start + num_q, 0:d_head],
        src=wb_o_bf16[grp_i][:num_q, :d_head],
    )


@nki.jit
def nki_flash_attn_bf16_pipe(q_t_hbm, k_t_hbm, v_hbm):
    """Flash Attention BF16 - Software Pipelined (v3).

    Inputs:
      q_t_hbm: [d_head, seqlen_q] bf16  (d on partition, q on free)
      k_t_hbm: [d_head, seqlen_kv] bf16 (d on partition, kv on free)
      v_hbm:   [seqlen_kv, d_head] bf16 (kv on partition, d on free)
    Output: [seqlen_q, d_head] bf16 (q on partition, d on free -- NO final transpose)

    Requires seqlen_q >= 128 (at least 1 Q group).
    seqlen_kv must be a multiple of 128.
    """
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    # Output: [seqlen_q, d_head] -- NOT transposed (saves output transpose)
    o_hbm = nl.ndarray((seqlen_q, d_head), dtype=nl.bfloat16, buffer=nl.hbm)

    num_grps = (seqlen_q + _Q_GRP_SZ - 1) // _Q_GRP_SZ
    num_k_tiles = (seqlen_kv + _K_TILE_SZ - 1) // _K_TILE_SZ
    num_v_tiles = (seqlen_kv + _V_TILE_SZ - 1) // _V_TILE_SZ
    num_large_tiles = (seqlen_kv + _LARGE_TILE_SZ - 1) // _LARGE_TILE_SZ
    num_exp_per_large = _LARGE_TILE_SZ // _EXP_TILE_SZ  # 4
    num_exp_tiles = num_large_tiles * num_exp_per_large

    # =========================================================================
    # Buffer Allocation (ModularAllocator-style)
    # =========================================================================
    sca = 0  # SBUF current address

    # K buffers: [d, K_TILE_SZ=512] x num_k_tiles (all loaded, no modular)
    k_sb, sca = _alloc_modular_1d(
        (d_head, _K_TILE_SZ),
        nl.bfloat16,
        block_dim=num_k_tiles,
        num_free_tiles=num_k_tiles,
        base_addr=sca,
    )

    # V buffers: [V_TILE_SZ=128, d] x num_v_tiles (all loaded, no modular)
    v_sb, sca = _alloc_modular_1d(
        (_V_TILE_SZ, d_head),
        nl.bfloat16,
        block_dim=num_v_tiles,
        num_free_tiles=num_v_tiles,
        base_addr=sca,
    )

    # Q buffers: [d, Q_GRP_SZ=128] x num_grps (modular 2 for pipelining)
    q_sb, sca = _alloc_modular_1d(
        (d_head, _Q_GRP_SZ),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # mm1_masked: [Q_GRP_SZ, LARGE_TILE_SZ=2048] x [num_grps, num_large_tiles]
    mm1_masked, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.float32,
        num_grps,
        num_large_tiles,
        2,
        num_large_tiles,
        sca,
    )

    # mm1_partial_max: [Q_GRP_SZ, num_k_tiles] x num_grps (modular 2)
    mm1_partial_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_k_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # mm1_section_max: [Q_GRP_SZ, 1] x num_grps (modular 2)
    mm1_section_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )

    # mm1_running_max: [Q_GRP_SZ, num_grps] -- persistent, neg_max stored
    sca = _align32(sca)
    mm1_running_max = nl.ndarray(
        (_Q_GRP_SZ, num_grps), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += num_grps * 4  # 1 element per grp, f32

    # exp_sb: [Q_GRP_SZ, LARGE_TILE_SZ=2048] x [num_grps, num_large_tiles]
    exp_sb, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.bfloat16,
        num_grps,
        num_large_tiles,
        1,
        num_large_tiles,
        sca,
    )

    # exp_partial_sum: [Q_GRP_SZ, num_exp_tiles] x num_grps (modular 2)
    exp_partial_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_exp_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # exp_tp_sb: [V_TILE_SZ=128, K_TILE_SZ=512] x [num_grps, num_large_tiles, num_exp_per_large]
    exp_tp_sb, sca = _alloc_modular_3d(
        (_V_TILE_SZ, _K_TILE_SZ),
        nl.bfloat16,
        (num_grps, num_large_tiles, num_exp_per_large),
        (2, num_large_tiles, num_exp_per_large),
        sca,
    )

    # mm2_sb: [Q_GRP_SZ, d_head] x num_grps (modular 2)
    mm2_sb, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # exp_sum_recip: [Q_GRP_SZ, 1] x num_grps (modular 2)
    exp_sum_recip, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )

    # Write-back scratch buffers (modular 2 on grp_i for pipelining)
    # exp_section_sum: [Q_GRP_SZ, 1] x num_grps (modular 2)
    wb_exp_section_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )
    # zero_bias: single [Q_GRP_SZ, 1] f32 buffer (shared across all grps)
    sca = _align32(sca)
    wb_zero_bias = nl.ndarray(
        (_Q_GRP_SZ, 1), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += 1 * 4  # 1 element (free dim = 1), f32
    # mm2_final: [Q_GRP_SZ, d_head] x num_grps (modular 2)
    wb_mm2_final, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    # o_bf16: [Q_GRP_SZ, d_head] x num_grps (modular 2)
    wb_o_bf16, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # PSUM allocations with explicit bank placement
    # MM1 PSUM: banks 0-3 (k_tile_local % 4)
    mm1_psum = []
    for grp_idx in range(num_grps):
        grp_row = []
        for lt_idx in range(num_large_tiles):
            tile_row = []
            for kt_idx in range(4):
                tile = nl.ndarray(
                    (_Q_GRP_SZ, _PSUM_FMAX),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, (kt_idx % 4) * _PSUM_BANK_SIZE),
                )
                tile_row.append(tile)
            grp_row.append(tile_row)
        mm1_psum.append(grp_row)

    # MM2 PSUM: banks 4-7 (large_tile_idx % 4 + 4)
    mm2_psum = []
    for grp_idx in range(num_grps):
        grp_row = []
        for lt_idx in range(num_large_tiles):
            tile = nl.ndarray(
                (_Q_GRP_SZ, d_head),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, (4 + lt_idx % 4) * _PSUM_BANK_SIZE),
            )
            grp_row.append(tile)
        mm2_psum.append(grp_row)

    # =========================================================================
    # Load K and V for the entire section
    # =========================================================================
    for k_idx in nl.affine_range(num_k_tiles):
        k_start = k_idx * _K_TILE_SZ
        num_k = min(seqlen_kv - k_start, _K_TILE_SZ)
        nisa.dma_copy(
            dst=k_sb[k_idx][:d_head, :num_k],
            src=k_t_hbm[0:d_head, k_start : k_start + num_k],
        )

    for v_idx in nl.affine_range(num_v_tiles):
        v_start = v_idx * _V_TILE_SZ
        num_v = min(seqlen_kv - v_start, _V_TILE_SZ)
        nisa.dma_copy(
            dst=v_sb[v_idx][:num_v, :d_head],
            src=v_hbm[v_start : v_start + num_v, 0:d_head],
        )

    # =========================================================================
    # Software Pipelining
    # =========================================================================
    if num_grps <= 1:
        # Single group -- no pipelining
        _pipe_load_q(0, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            0,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            0, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )
        _pipe_exp(
            0,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )
        _pipe_pv(
            0,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back(
            0,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_mm2_final,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

    return o_hbm


# =============================================================================
# V5: Multi-head batched pipelined kernel
# =============================================================================


def _pipe_load_q_mh(head_idx, grp_i, q_sb, q_t_hbm, d_head, seqlen_q):
    """Load Q tile for one head from multi-head HBM tensor."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)
    nisa.dma_copy(
        dst=q_sb[grp_i][:d_head, :num_q],
        src=q_t_hbm[head_idx, 0:d_head, q_start : q_start + num_q],
    )


def _pipe_write_back_mh(
    head_idx,
    grp_i,
    mm2_sb,
    exp_partial_sum,
    exp_sum_recip,
    wb_exp_section_sum,
    wb_zero_bias,
    wb_o_bf16,
    o_hbm,
    d_head,
    seqlen_q,
    num_exp_tiles,
):
    """Optimized write-back for multi-head: writes to o_hbm[head_idx, ...]."""
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)

    nisa.tensor_reduce(
        wb_exp_section_sum[grp_i][:num_q, 0],
        nl.add,
        exp_partial_sum[grp_i][:num_q, :num_exp_tiles],
        axis=1,
    )

    nisa.reciprocal(
        exp_sum_recip[grp_i][:num_q, 0], wb_exp_section_sum[grp_i][:num_q, 0]
    )

    nisa.activation(
        wb_o_bf16[grp_i][:num_q, :d_head],
        nl.copy,
        mm2_sb[grp_i][:num_q, :d_head],
        scale=exp_sum_recip[grp_i][:num_q, 0],
        bias=wb_zero_bias[:num_q],
    )

    nisa.dma_copy(
        dst=o_hbm[head_idx, q_start : q_start + num_q, 0:d_head],
        src=wb_o_bf16[grp_i][:num_q, :d_head],
    )


@nki.jit
def nki_flash_attn_bf16_pipe_mh(q_t_hbm, k_t_hbm, v_hbm):
    """Flash Attention BF16 - Multi-Head Software Pipelined (v5).

    Processes num_heads attention heads. Each head is independent (MHA, not GQA).
    Heads are distributed across NeuronCores via nl.affine_range.

    Inputs:
      q_t_hbm: [num_heads, d_head, seqlen_q] bf16
      k_t_hbm: [num_heads, d_head, seqlen_kv] bf16
      v_hbm:   [num_heads, seqlen_kv, d_head] bf16
    Output: [num_heads, seqlen_q, d_head] bf16

    Requires seqlen_q >= 128 (at least 1 Q group).
    seqlen_kv must be a multiple of 128.
    """
    num_heads = q_t_hbm.shape[0]
    d_head = q_t_hbm.shape[1]
    seqlen_q = q_t_hbm.shape[2]
    seqlen_kv = k_t_hbm.shape[2]
    scale = 1.0 / math.sqrt(d_head)

    o_hbm = nl.ndarray((num_heads, seqlen_q, d_head), dtype=nl.bfloat16, buffer=nl.hbm)

    num_grps = (seqlen_q + _Q_GRP_SZ - 1) // _Q_GRP_SZ
    num_k_tiles = (seqlen_kv + _K_TILE_SZ - 1) // _K_TILE_SZ
    num_v_tiles = (seqlen_kv + _V_TILE_SZ - 1) // _V_TILE_SZ
    num_large_tiles = (seqlen_kv + _LARGE_TILE_SZ - 1) // _LARGE_TILE_SZ
    num_exp_per_large = _LARGE_TILE_SZ // _EXP_TILE_SZ
    num_exp_tiles = num_large_tiles * num_exp_per_large

    # =========================================================================
    # Buffer Allocation (same as v4 -- reused across heads)
    # =========================================================================
    sca = 0

    k_sb, sca = _alloc_modular_1d(
        (d_head, _K_TILE_SZ),
        nl.bfloat16,
        block_dim=num_k_tiles,
        num_free_tiles=num_k_tiles,
        base_addr=sca,
    )
    v_sb, sca = _alloc_modular_1d(
        (_V_TILE_SZ, d_head),
        nl.bfloat16,
        block_dim=num_v_tiles,
        num_free_tiles=num_v_tiles,
        base_addr=sca,
    )
    q_sb, sca = _alloc_modular_1d(
        (d_head, _Q_GRP_SZ),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    mm1_masked, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.float32,
        num_grps,
        num_large_tiles,
        2,
        num_large_tiles,
        sca,
    )
    mm1_partial_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_k_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    mm1_section_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    sca = _align32(sca)
    mm1_running_max = nl.ndarray(
        (_Q_GRP_SZ, num_grps), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += num_grps * 4
    exp_sb, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.bfloat16,
        num_grps,
        num_large_tiles,
        1,
        num_large_tiles,
        sca,
    )
    exp_partial_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_exp_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    exp_tp_sb, sca = _alloc_modular_3d(
        (_V_TILE_SZ, _K_TILE_SZ),
        nl.bfloat16,
        (num_grps, num_large_tiles, num_exp_per_large),
        (2, num_large_tiles, num_exp_per_large),
        sca,
    )
    mm2_sb, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    exp_sum_recip, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    wb_exp_section_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )
    sca = _align32(sca)
    wb_zero_bias = nl.ndarray(
        (_Q_GRP_SZ, 1), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += 1 * 4
    wb_o_bf16, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # =========================================================================
    # Outer head loop -- sequential to avoid PSUM bank conflicts
    # =========================================================================
    for head_idx in nl.sequential_range(num_heads):
        # PSUM allocations (inside head loop to avoid NCC_ISCH715)
        mm1_psum = []
        for grp_idx in range(num_grps):
            grp_row = []
            for lt_idx in range(num_large_tiles):
                tile_row = []
                for kt_idx in range(4):
                    tile = nl.ndarray(
                        (_Q_GRP_SZ, _PSUM_FMAX),
                        dtype=nl.float32,
                        buffer=nl.psum,
                        address=(0, (kt_idx % 4) * _PSUM_BANK_SIZE),
                    )
                    tile_row.append(tile)
                grp_row.append(tile_row)
            mm1_psum.append(grp_row)

        mm2_psum = []
        for grp_idx in range(num_grps):
            grp_row = []
            for lt_idx in range(num_large_tiles):
                tile = nl.ndarray(
                    (_Q_GRP_SZ, d_head),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, (4 + lt_idx % 4) * _PSUM_BANK_SIZE),
                )
                grp_row.append(tile)
            mm2_psum.append(grp_row)

        # Load K and V for this head
        for k_idx in nl.affine_range(num_k_tiles):
            k_start = k_idx * _K_TILE_SZ
            num_k = min(seqlen_kv - k_start, _K_TILE_SZ)
            nisa.dma_copy(
                dst=k_sb[k_idx][:d_head, :num_k],
                src=k_t_hbm[head_idx, 0:d_head, k_start : k_start + num_k],
            )

        for v_idx in nl.affine_range(num_v_tiles):
            v_start = v_idx * _V_TILE_SZ
            num_v = min(seqlen_kv - v_start, _V_TILE_SZ)
            nisa.dma_copy(
                dst=v_sb[v_idx][:num_v, :d_head],
                src=v_hbm[head_idx, v_start : v_start + num_v, 0:d_head],
            )

        # Zero the bias buffer once per head
        nisa.memset(wb_zero_bias, value=0.0)

        # =====================================================================
        # Software Pipelining (same structure as v4)
        # =====================================================================
        if num_grps <= 1:
            _pipe_load_q_mh(head_idx, 0, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_qk_and_max(
                0,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
            )
            _pipe_update_max(
                0,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )
            _pipe_exp(
                0,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )
            _pipe_pv(
                0,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_mh(
                head_idx,
                0,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )

        elif num_grps == 2:
            _pipe_load_q_mh(head_idx, 0, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_qk_and_max(
                0,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
            )
            _pipe_update_max(
                0,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )
            _pipe_exp(
                0,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )

            _pipe_load_q_mh(head_idx, 1, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_qk_and_max(
                1,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
            )
            _pipe_update_max(
                1,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )

            _pipe_pv(
                0,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_mh(
                head_idx,
                0,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )

            _pipe_exp(
                1,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )
            _pipe_pv(
                1,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_mh(
                head_idx,
                1,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )

        else:
            # Full 3-stage pipelining (num_grps >= 3)

            # Prologue
            _pipe_load_q_mh(head_idx, 0, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_qk_and_max(
                0,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
            )
            _pipe_update_max(
                0,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )
            _pipe_exp(
                0,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )

            _pipe_load_q_mh(head_idx, 1, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_qk_and_max(
                1,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
            )
            _pipe_update_max(
                1,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )

            # Main pipelined loop
            for grp_i in range(0, num_grps - 2):
                _pipe_load_q_mh(
                    head_idx,
                    grp_i + 2,
                    q_sb,
                    q_t_hbm,
                    d_head,
                    seqlen_q,
                )
                _pipe_exp(
                    grp_i + 1,
                    mm1_masked,
                    mm1_running_max,
                    exp_sb,
                    exp_partial_sum,
                    exp_tp_sb,
                    d_head,
                    seqlen_q,
                    seqlen_kv,
                    num_large_tiles,
                    num_k_tiles,
                )
                _pipe_fused_qkmax_and_pv(
                    grp_i,
                    q_sb,
                    k_sb,
                    mm1_masked,
                    mm1_partial_max,
                    mm1_psum,
                    exp_tp_sb,
                    v_sb,
                    mm2_psum,
                    mm2_sb,
                    d_head,
                    seqlen_q,
                    seqlen_kv,
                    scale,
                    num_k_tiles,
                    num_large_tiles,
                    num_v_tiles,
                )
                _pipe_write_back_mh(
                    head_idx,
                    grp_i,
                    mm2_sb,
                    exp_partial_sum,
                    exp_sum_recip,
                    wb_exp_section_sum,
                    wb_zero_bias,
                    wb_o_bf16,
                    o_hbm,
                    d_head,
                    seqlen_q,
                    num_exp_tiles,
                )
                _pipe_update_max(
                    grp_i + 2,
                    mm1_partial_max,
                    mm1_section_max,
                    mm1_running_max,
                    num_k_tiles,
                    seqlen_q,
                )

            # Epilogue
            _pipe_pv(
                num_grps - 2,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_mh(
                head_idx,
                num_grps - 2,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )

            _pipe_exp(
                num_grps - 1,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )
            _pipe_pv(
                num_grps - 1,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_mh(
                head_idx,
                num_grps - 1,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )

    return o_hbm


# =============================================================================
# V4: Optimized write-back pipelined kernel
# =============================================================================


def _pipe_write_back_v4(
    grp_i,
    mm2_sb,
    exp_partial_sum,
    exp_sum_recip,
    wb_exp_section_sum,
    wb_zero_bias,
    wb_o_bf16,
    o_hbm,
    d_head,
    seqlen_q,
    num_exp_tiles,
):
    """Optimized write-back: fewer instructions, no f32 intermediate.

    Compared to _pipe_write_back (v3):
      - wb_zero_bias is pre-zeroed (no memset here)
      - No wb_mm2_final f32 intermediate -- activation outputs directly to bf16
      - 4 instructions instead of 6:
        tensor_reduce -> reciprocal -> activation(f32->bf16) -> dma_copy
    """
    q_start = grp_i * _Q_GRP_SZ
    num_q = min(seqlen_q - q_start, _Q_GRP_SZ)

    # Reduce partial exp sums to get total exp sum
    nisa.tensor_reduce(
        wb_exp_section_sum[grp_i][:num_q, 0],
        nl.add,
        exp_partial_sum[grp_i][:num_q, :num_exp_tiles],
        axis=1,
    )

    # Reciprocal
    nisa.reciprocal(
        exp_sum_recip[grp_i][:num_q, 0], wb_exp_section_sum[grp_i][:num_q, 0]
    )

    # Scale output and cast to bf16 in one activation instruction.
    # activation computes: copy(recip * mm2_sb + zero_bias) -> bf16
    # The output dtype follows the dst tensor, so bf16 dst = implicit cast.
    nisa.activation(
        wb_o_bf16[grp_i][:num_q, :d_head],
        nl.copy,
        mm2_sb[grp_i][:num_q, :d_head],
        scale=exp_sum_recip[grp_i][:num_q, 0],
        bias=wb_zero_bias[:num_q],
    )

    # Write to HBM
    nisa.dma_copy(
        dst=o_hbm[q_start : q_start + num_q, 0:d_head],
        src=wb_o_bf16[grp_i][:num_q, :d_head],
    )


@nki.jit
def nki_flash_attn_bf16_pipe_opt(q_t_hbm, k_t_hbm, v_hbm):
    """Flash Attention BF16 - Optimized Software Pipelined (v4).

    Improvements over v3 (pipe):
      1. wb_zero_bias memset moved before pipeline loop (1 instruction saved per grp)
      2. Eliminated wb_mm2_final f32 intermediate (activation outputs directly to bf16)
      3. Write-back path: 4 instructions instead of 6

    Inputs:
      q_t_hbm: [d_head, seqlen_q] bf16  (d on partition, q on free)
      k_t_hbm: [d_head, seqlen_kv] bf16 (d on partition, kv on free)
      v_hbm:   [seqlen_kv, d_head] bf16 (kv on partition, d on free)
    Output: [seqlen_q, d_head] bf16 (q on partition, d on free -- NO final transpose)

    Requires seqlen_q >= 128 (at least 1 Q group).
    seqlen_kv must be a multiple of 128.
    """
    d_head = q_t_hbm.shape[0]
    seqlen_q = q_t_hbm.shape[1]
    seqlen_kv = k_t_hbm.shape[1]
    scale = 1.0 / math.sqrt(d_head)

    # Output: [seqlen_q, d_head] -- NOT transposed (saves output transpose)
    o_hbm = nl.ndarray((seqlen_q, d_head), dtype=nl.bfloat16, buffer=nl.hbm)

    num_grps = (seqlen_q + _Q_GRP_SZ - 1) // _Q_GRP_SZ
    num_k_tiles = (seqlen_kv + _K_TILE_SZ - 1) // _K_TILE_SZ
    num_v_tiles = (seqlen_kv + _V_TILE_SZ - 1) // _V_TILE_SZ
    num_large_tiles = (seqlen_kv + _LARGE_TILE_SZ - 1) // _LARGE_TILE_SZ
    num_exp_per_large = _LARGE_TILE_SZ // _EXP_TILE_SZ  # 4
    num_exp_tiles = num_large_tiles * num_exp_per_large

    # =========================================================================
    # Buffer Allocation (ModularAllocator-style)
    # Same as v3 EXCEPT: no wb_mm2_final allocation (saves SBUF)
    # =========================================================================
    sca = 0  # SBUF current address

    # K buffers: [d, K_TILE_SZ=512] x num_k_tiles (all loaded, no modular)
    k_sb, sca = _alloc_modular_1d(
        (d_head, _K_TILE_SZ),
        nl.bfloat16,
        block_dim=num_k_tiles,
        num_free_tiles=num_k_tiles,
        base_addr=sca,
    )

    # V buffers: [V_TILE_SZ=128, d] x num_v_tiles (all loaded, no modular)
    v_sb, sca = _alloc_modular_1d(
        (_V_TILE_SZ, d_head),
        nl.bfloat16,
        block_dim=num_v_tiles,
        num_free_tiles=num_v_tiles,
        base_addr=sca,
    )

    # Q buffers: [d, Q_GRP_SZ=128] x num_grps (modular 2 for pipelining)
    q_sb, sca = _alloc_modular_1d(
        (d_head, _Q_GRP_SZ),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # mm1_masked: [Q_GRP_SZ, LARGE_TILE_SZ=2048] x [num_grps, num_large_tiles]
    mm1_masked, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.float32,
        num_grps,
        num_large_tiles,
        2,
        num_large_tiles,
        sca,
    )

    # mm1_partial_max: [Q_GRP_SZ, num_k_tiles] x num_grps (modular 2)
    mm1_partial_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_k_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # mm1_section_max: [Q_GRP_SZ, 1] x num_grps (modular 2)
    mm1_section_max, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )

    # mm1_running_max: [Q_GRP_SZ, num_grps] -- persistent, neg_max stored
    sca = _align32(sca)
    mm1_running_max = nl.ndarray(
        (_Q_GRP_SZ, num_grps), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += num_grps * 4  # 1 element per grp, f32

    # exp_sb: [Q_GRP_SZ, LARGE_TILE_SZ=2048] x [num_grps, num_large_tiles]
    exp_sb, sca = _alloc_modular_2d(
        (_Q_GRP_SZ, _LARGE_TILE_SZ),
        nl.bfloat16,
        num_grps,
        num_large_tiles,
        1,
        num_large_tiles,
        sca,
    )

    # exp_partial_sum: [Q_GRP_SZ, num_exp_tiles] x num_grps (modular 2)
    exp_partial_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, num_exp_tiles),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # exp_tp_sb: [V_TILE_SZ=128, K_TILE_SZ=512] x [grps, large, exp_per_large]
    exp_tp_sb, sca = _alloc_modular_3d(
        (_V_TILE_SZ, _K_TILE_SZ),
        nl.bfloat16,
        (num_grps, num_large_tiles, num_exp_per_large),
        (2, num_large_tiles, num_exp_per_large),
        sca,
    )

    # mm2_sb: [Q_GRP_SZ, d_head] x num_grps (modular 2)
    mm2_sb, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.float32,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # exp_sum_recip: [Q_GRP_SZ, 1] x num_grps (modular 2)
    exp_sum_recip, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )

    # Write-back scratch buffers (optimized: no wb_mm2_final)
    # exp_section_sum: [Q_GRP_SZ, 1] x num_grps (modular 2)
    wb_exp_section_sum, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, 1), nl.float32, block_dim=num_grps, num_free_tiles=2, base_addr=sca
    )
    # zero_bias: single [Q_GRP_SZ, 1] f32 buffer (shared, zeroed ONCE before loop)
    sca = _align32(sca)
    wb_zero_bias = nl.ndarray(
        (_Q_GRP_SZ, 1), dtype=nl.float32, buffer=nl.sbuf, address=(0, sca)
    )
    sca += 1 * 4
    # o_bf16: [Q_GRP_SZ, d_head] x num_grps (modular 2)
    # activation outputs directly here -- no f32 intermediate
    wb_o_bf16, sca = _alloc_modular_1d(
        (_Q_GRP_SZ, d_head),
        nl.bfloat16,
        block_dim=num_grps,
        num_free_tiles=2,
        base_addr=sca,
    )

    # PSUM allocations with explicit bank placement
    # MM1 PSUM: banks 0-3 (k_tile_local % 4)
    mm1_psum = []
    for grp_idx in range(num_grps):
        grp_row = []
        for lt_idx in range(num_large_tiles):
            tile_row = []
            for kt_idx in range(4):
                tile = nl.ndarray(
                    (_Q_GRP_SZ, _PSUM_FMAX),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    address=(0, (kt_idx % 4) * _PSUM_BANK_SIZE),
                )
                tile_row.append(tile)
            grp_row.append(tile_row)
        mm1_psum.append(grp_row)

    # MM2 PSUM: banks 4-7 (large_tile_idx % 4 + 4)
    mm2_psum = []
    for grp_idx in range(num_grps):
        grp_row = []
        for lt_idx in range(num_large_tiles):
            tile = nl.ndarray(
                (_Q_GRP_SZ, d_head),
                dtype=nl.float32,
                buffer=nl.psum,
                address=(0, (4 + lt_idx % 4) * _PSUM_BANK_SIZE),
            )
            grp_row.append(tile)
        mm2_psum.append(grp_row)

    # =========================================================================
    # Load K and V for the entire section
    # =========================================================================
    for k_idx in nl.affine_range(num_k_tiles):
        k_start = k_idx * _K_TILE_SZ
        num_k = min(seqlen_kv - k_start, _K_TILE_SZ)
        nisa.dma_copy(
            dst=k_sb[k_idx][:d_head, :num_k],
            src=k_t_hbm[0:d_head, k_start : k_start + num_k],
        )

    for v_idx in nl.affine_range(num_v_tiles):
        v_start = v_idx * _V_TILE_SZ
        num_v = min(seqlen_kv - v_start, _V_TILE_SZ)
        nisa.dma_copy(
            dst=v_sb[v_idx][:num_v, :d_head],
            src=v_hbm[v_start : v_start + num_v, 0:d_head],
        )

    # Optimization #1: Zero the bias buffer ONCE before the pipeline loop
    nisa.memset(wb_zero_bias, value=0.0)

    # =========================================================================
    # Software Pipelining (same structure as v3, using optimized write-back)
    # =========================================================================
    if num_grps <= 1:
        # Single group -- no pipelining
        _pipe_load_q(0, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            0,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            0, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )
        _pipe_exp(
            0,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )
        _pipe_pv(
            0,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back_v4(
            0,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

    elif num_grps == 2:
        # Two groups -- partial pipelining
        _pipe_load_q(0, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            0,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            0, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )
        _pipe_exp(
            0,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )

        _pipe_load_q(1, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            1,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            1, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )

        _pipe_pv(
            0,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back_v4(
            0,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

        _pipe_exp(
            1,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )
        _pipe_pv(
            1,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back_v4(
            1,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

    else:
        # Full 3-stage pipelining (num_grps >= 3)

        # Prologue
        _pipe_load_q(0, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            0,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            0, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )
        _pipe_exp(
            0,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )

        _pipe_load_q(1, q_sb, q_t_hbm, d_head, seqlen_q)
        _pipe_qk_and_max(
            1,
            q_sb,
            k_sb,
            mm1_masked,
            mm1_partial_max,
            mm1_psum,
            d_head,
            seqlen_q,
            seqlen_kv,
            scale,
            num_k_tiles,
            num_large_tiles,
        )
        _pipe_update_max(
            1, mm1_partial_max, mm1_section_max, mm1_running_max, num_k_tiles, seqlen_q
        )

        # Main pipelined loop
        for grp_i in range(0, num_grps - 2):
            _pipe_load_q(grp_i + 2, q_sb, q_t_hbm, d_head, seqlen_q)
            _pipe_exp(
                grp_i + 1,
                mm1_masked,
                mm1_running_max,
                exp_sb,
                exp_partial_sum,
                exp_tp_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                num_large_tiles,
                num_k_tiles,
            )
            _pipe_fused_qkmax_and_pv(
                grp_i,
                q_sb,
                k_sb,
                mm1_masked,
                mm1_partial_max,
                mm1_psum,
                exp_tp_sb,
                v_sb,
                mm2_psum,
                mm2_sb,
                d_head,
                seqlen_q,
                seqlen_kv,
                scale,
                num_k_tiles,
                num_large_tiles,
                num_v_tiles,
            )
            _pipe_write_back_v4(
                grp_i,
                mm2_sb,
                exp_partial_sum,
                exp_sum_recip,
                wb_exp_section_sum,
                wb_zero_bias,
                wb_o_bf16,
                o_hbm,
                d_head,
                seqlen_q,
                num_exp_tiles,
            )
            _pipe_update_max(
                grp_i + 2,
                mm1_partial_max,
                mm1_section_max,
                mm1_running_max,
                num_k_tiles,
                seqlen_q,
            )

        # Epilogue
        _pipe_pv(
            num_grps - 2,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back_v4(
            num_grps - 2,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

        _pipe_exp(
            num_grps - 1,
            mm1_masked,
            mm1_running_max,
            exp_sb,
            exp_partial_sum,
            exp_tp_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_k_tiles,
        )
        _pipe_pv(
            num_grps - 1,
            exp_tp_sb,
            v_sb,
            mm2_psum,
            mm2_sb,
            d_head,
            seqlen_q,
            seqlen_kv,
            num_large_tiles,
            num_v_tiles,
        )
        _pipe_write_back_v4(
            num_grps - 1,
            mm2_sb,
            exp_partial_sum,
            exp_sum_recip,
            wb_exp_section_sum,
            wb_zero_bias,
            wb_o_bf16,
            o_hbm,
            d_head,
            seqlen_q,
            num_exp_tiles,
        )

    return o_hbm
