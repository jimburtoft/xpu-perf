"""Debug NKI flash attention -- output every intermediate to HBM."""

import nki
import nki.language as nl
import nki.isa as nisa
import torch
import torch_neuronx
import os
import math

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)

Q_TILE = 128
KV_TILE = 128


@nki.jit
def debug_flash_attn(
    q_t_hbm, k_t_hbm, v_t_hbm, neg_inf_hbm, zeros_small_hbm, zeros_large_hbm
):
    """Single-tile flash attention with all intermediates written to HBM."""
    d = q_t_hbm.shape[0]  # 128
    sq = q_t_hbm.shape[1]  # 128
    skv = k_t_hbm.shape[1]  # 128
    scale = 1.0 / math.sqrt(d)

    # Outputs: 10 debug tensors + final output
    o_t_hbm = nl.ndarray((d, sq), dtype=nl.bfloat16, buffer=nl.hbm)
    dbg_s = nl.ndarray((sq, skv), dtype=nl.float32, buffer=nl.hbm)  # 0: raw scores
    dbg_s_scaled = nl.ndarray(
        (sq, skv), dtype=nl.float32, buffer=nl.hbm
    )  # 1: scaled scores
    dbg_tile_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.hbm)  # 2: tile max
    dbg_new_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.hbm)  # 3: new max
    dbg_correction = nl.ndarray(
        (sq, 1), dtype=nl.float32, buffer=nl.hbm
    )  # 4: correction
    dbg_p = nl.ndarray((sq, skv), dtype=nl.float32, buffer=nl.hbm)  # 5: P (exp)
    dbg_tile_sum = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.hbm)  # 6: tile sum
    dbg_rsum = nl.ndarray(
        (sq, 1), dtype=nl.float32, buffer=nl.hbm
    )  # 7: running sum after
    dbg_pv = nl.ndarray((sq, d), dtype=nl.float32, buffer=nl.hbm)  # 8: PV result
    dbg_rout = nl.ndarray(
        (sq, d), dtype=nl.float32, buffer=nl.hbm
    )  # 9: running output after

    # Load Q, K
    q_tile = nl.ndarray((d, sq), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_tile, src=q_t_hbm[0:d, 0:sq])
    k_tile = nl.ndarray((d, skv), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_tile, src=k_t_hbm[0:d, 0:skv])

    # Init accumulators from HBM
    running_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_max, src=neg_inf_hbm[0:sq, 0:1])
    running_sum = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_sum, src=zeros_small_hbm[0:sq, 0:1])
    running_output = nl.ndarray((sq, d), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=running_output, src=zeros_large_hbm[0:sq, 0:d])

    # MM1: S[q,kv] = Q^T @ K
    s_psum = nl.ndarray((sq, skv), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=s_psum, stationary=q_tile, moving=k_tile)
    s_sbuf = nl.ndarray((sq, skv), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=s_sbuf, src=s_psum)

    # Debug 0: raw scores
    nisa.dma_copy(dst=dbg_s[0:sq, 0:skv], src=s_sbuf)

    # Scale
    nisa.tensor_scalar(dst=s_sbuf, data=s_sbuf, op0=nl.multiply, operand0=scale)

    # Debug 1: scaled scores
    nisa.dma_copy(dst=dbg_s_scaled[0:sq, 0:skv], src=s_sbuf)

    # Max reduce
    tile_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_max, data=s_sbuf, op=nl.maximum, axis=1)
    nisa.dma_copy(dst=dbg_tile_max[0:sq, 0:1], src=tile_max)

    # New max
    new_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=new_max, data1=running_max, data2=tile_max, op=nl.maximum)
    nisa.dma_copy(dst=dbg_new_max[0:sq, 0:1], src=new_max)

    # Correction: exp(running_max - new_max)
    # activation formula: op(scale * data + bias)
    # exp(-1.0 * new_max + running_max) -> data=new_max, bias=running_max, scale=-1.0
    correction = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=correction, op=nl.exp, data=new_max, bias=running_max, scale=-1.0
    )
    nisa.dma_copy(dst=dbg_correction[0:sq, 0:1], src=correction)

    # P = exp(S - new_max)
    # Negate new_max, then exp(S + neg_max) via activation(data=S, bias=neg_max)
    neg_new_max = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_new_max, data=new_max, op0=nl.multiply, operand0=-1.0)
    p_f32 = nl.ndarray((sq, skv), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=p_f32, op=nl.exp, data=s_sbuf, bias=neg_new_max)
    nisa.dma_copy(dst=dbg_p[0:sq, 0:skv], src=p_f32)

    # Tile sum
    tile_sum = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=tile_sum, data=p_f32, op=nl.add, axis=1)
    nisa.dma_copy(dst=dbg_tile_sum[0:sq, 0:1], src=tile_sum)

    # running_sum update
    nisa.tensor_tensor(
        dst=running_sum, data1=running_sum, data2=correction, op=nl.multiply
    )
    nisa.tensor_tensor(dst=running_sum, data1=running_sum, data2=tile_sum, op=nl.add)
    nisa.dma_copy(dst=dbg_rsum[0:sq, 0:1], src=running_sum)

    # Rescale running_output
    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=correction
    )

    # MM2: P_T^T @ V_T = [q, d]
    p_bf16 = nl.ndarray((sq, skv), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p_bf16, src=p_f32)
    # Transpose P
    p_t_psum = nl.ndarray((skv, sq), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=p_t_psum, data=p_bf16)
    p_t = nl.ndarray((skv, sq), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=p_t, src=p_t_psum)

    # Load and transpose V
    v_tile = nl.ndarray((d, skv), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=v_tile, src=v_t_hbm[0:d, 0:skv])
    v_t_psum = nl.ndarray((skv, d), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=v_t_psum, data=v_tile)
    v_t = nl.ndarray((skv, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=v_t, src=v_t_psum)

    # MM2
    pv_psum = nl.ndarray((sq, d), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=pv_psum, stationary=p_t, moving=v_t)
    pv_sbuf = nl.ndarray((sq, d), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pv_sbuf, src=pv_psum)

    nisa.dma_copy(dst=dbg_pv[0:sq, 0:d], src=pv_sbuf)

    nisa.tensor_tensor(
        dst=running_output, data1=running_output, data2=pv_sbuf, op=nl.add
    )
    nisa.dma_copy(dst=dbg_rout[0:sq, 0:d], src=running_output)

    # Finalize
    sum_recip = nl.ndarray((sq, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(sum_recip, running_sum)
    nisa.activation(
        dst=running_output, op=nl.copy, data=running_output, scale=sum_recip
    )

    o_bf16 = nl.ndarray((sq, d), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_bf16, src=running_output)
    o_t_psum = nl.ndarray((d, sq), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=o_t_psum, data=o_bf16)
    o_t_sbuf = nl.ndarray((d, sq), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_t_sbuf, src=o_t_psum)
    nisa.dma_copy(dst=o_t_hbm[0:d, 0:sq], src=o_t_sbuf)

    return (
        o_t_hbm,
        dbg_s,
        dbg_s_scaled,
        dbg_tile_max,
        dbg_new_max,
        dbg_correction,
        dbg_p,
        dbg_tile_sum,
        dbg_rsum,
        dbg_pv,
        dbg_rout,
    )


# Run
Q = torch.randn(128, 128, dtype=torch.bfloat16) * 0.1
K = torch.randn(128, 128, dtype=torch.bfloat16) * 0.1
V = torch.randn(128, 128, dtype=torch.bfloat16) * 0.1
Q_t, K_t, V_t = Q.t().contiguous(), K.t().contiguous(), V.t().contiguous()
ni = torch.full((128, 1), -65504.0, dtype=torch.float32)
zs = torch.zeros((128, 1), dtype=torch.float32)
zl = torch.zeros((128, 128), dtype=torch.float32)

print("Tracing...")
traced = torch_neuronx.trace(
    debug_flash_attn,
    (Q_t, K_t, V_t, ni, zs, zl),
    compiler_args=["--auto-cast", "none"],
)
print("Running...")
results = traced(Q_t, K_t, V_t, ni, zs, zl)

names = [
    "output",
    "raw_scores",
    "scaled_scores",
    "tile_max",
    "new_max",
    "correction",
    "P_exp",
    "tile_sum",
    "running_sum",
    "PV",
    "running_output",
]

for name, tensor in zip(names, results):
    t = tensor.float()
    has_nan = t.isnan().any().item()
    has_inf = t.isinf().any().item()
    mn = t[~t.isnan()].min().item() if not t.isnan().all() else float("nan")
    mx = t[~t.isnan()].max().item() if not t.isnan().all() else float("nan")
    print(
        f"  {name:20s}  shape={str(list(t.shape)):15s}  nan={has_nan!s:5s}  inf={has_inf!s:5s}  min={mn:12.4f}  max={mx:12.4f}"
    )
