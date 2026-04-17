"""Test reciprocal and FP8 transpose primitives."""

import nki
import nki.language as nl
import nki.isa as nisa
import torch
import torch_neuronx
import os

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)


# Test 1: reciprocal with positional args (like nki-lib)
@nki.jit
def test_recip_positional(x_hbm):
    r_hbm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:1, 0:128])
    r = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(r, x)  # positional: dst, data
    nisa.dma_copy(dst=r_hbm[0:1, 0:128], src=r)
    return r_hbm


# Test 2: reciprocal in-place (like nki-lib attention_tkg.py line 1343)
@nki.jit
def test_recip_inplace(x_hbm):
    r_hbm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:1, 0:128])
    nisa.reciprocal(x, x)  # in-place
    nisa.dma_copy(dst=r_hbm[0:1, 0:128], src=x)
    return r_hbm


# Test 3: reciprocal via tensor_scalar
@nki.jit
def test_recip_via_scalar(x_hbm):
    r_hbm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:1, 0:128])
    r = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=r, data=x, op0=nl.reciprocal)
    nisa.dma_copy(dst=r_hbm[0:1, 0:128], src=r)
    return r_hbm


# Test 4: FP8 transpose -- cast to bf16 first, transpose, cast back
@nki.jit
def test_fp8_transpose_via_bf16(x_hbm):
    r_hbm = nl.ndarray((64, 128), dtype=nl.float32, buffer=nl.hbm)
    x_fp8 = nl.ndarray((128, 64), dtype=nl.float8_e5m2, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_fp8, src=x_hbm[0:128, 0:64])
    # Cast fp8 -> bf16, transpose, cast back
    x_bf16 = nl.ndarray((128, 64), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_bf16, src=x_fp8)
    x_t_psum = nl.ndarray((64, 128), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=x_t_psum, data=x_bf16)
    x_t = nl.ndarray((64, 128), dtype=nl.float8_e5m2, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_t, src=x_t_psum)
    # Store as f32 for verification
    x_t_f32 = nl.ndarray((64, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_t_f32, src=x_t)
    nisa.dma_copy(dst=r_hbm[0:64, 0:128], src=x_t_f32)
    return r_hbm


# Test 5: FP8 transpose directly with Vector Engine
@nki.jit
def test_fp8_transpose_ve(x_hbm):
    r_hbm = nl.ndarray((64, 128), dtype=nl.float32, buffer=nl.hbm)
    x_fp8 = nl.ndarray((128, 64), dtype=nl.float8_e5m2, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_fp8, src=x_hbm[0:128, 0:64])
    x_t_psum = nl.ndarray((64, 128), dtype=nl.float8_e5m2, buffer=nl.psum)
    nisa.nc_transpose(dst=x_t_psum, data=x_fp8, engine=nl.vector)
    x_t_f32 = nl.ndarray((64, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x_t_f32, src=x_t_psum)
    nisa.dma_copy(dst=r_hbm[0:64, 0:128], src=x_t_f32)
    return r_hbm


tests = [
    (
        "recip positional",
        test_recip_positional,
        torch.rand(1, 128, dtype=torch.float32) + 0.1,
    ),
    (
        "recip in-place",
        test_recip_inplace,
        torch.rand(1, 128, dtype=torch.float32) + 0.1,
    ),
    (
        "recip via tensor_scalar",
        test_recip_via_scalar,
        torch.rand(1, 128, dtype=torch.float32) + 0.1,
    ),
    (
        "fp8 transpose via bf16",
        test_fp8_transpose_via_bf16,
        torch.randn(128, 64, dtype=torch.bfloat16).to(torch.float8_e5m2),
    ),
    (
        "fp8 transpose VE",
        test_fp8_transpose_ve,
        torch.randn(128, 64, dtype=torch.bfloat16).to(torch.float8_e5m2),
    ),
]

for name, fn, x in tests:
    print(f"\nTest: {name}  input_shape={list(x.shape)} dtype={x.dtype}")
    try:
        traced = torch_neuronx.trace(fn, (x,), compiler_args=["--auto-cast", "none"])
        r = traced(x)
        print(f"  PASS  output_shape={list(r.shape)} dtype={r.dtype}")
        if "recip" in name:
            ref = 1.0 / x.float()
            cos = torch.nn.functional.cosine_similarity(
                r.float().flatten().unsqueeze(0), ref.flatten().unsqueeze(0)
            ).item()
            print(f"  cos_sim={cos:.6f}")
    except Exception as e:
        err_lines = str(e).strip().split("\n")
        relevant = [
            l.strip()
            for l in err_lines
            if "^--" in l or "IBIR" in l or "ISA" in l or "INLA" in l or "IXCG" in l
        ]
        print(f"  FAIL  {relevant[-1] if relevant else err_lines[-1][:150]}")
