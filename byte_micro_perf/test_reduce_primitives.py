"""Test NKI reduction primitives for flash attention softmax."""

import nki
import nki.language as nl
import nki.isa as nisa
import torch
import torch_neuronx
import os

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)


@nki.jit
def test_transpose_reduce(x_hbm):
    """Transpose [q,kv]->[kv,q] in PSUM, then tensor_reduce free dim."""
    r_hbm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:128])

    x_t_psum = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=x_t_psum, data=x)

    r_psum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.tensor_reduce(dst=r_psum, data=x_t_psum, op=nl.maximum, axis=[1])

    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r, src=r_psum)
    nisa.dma_copy(dst=r_hbm[0:128, 0:1], src=r)
    return r_hbm


@nki.jit
def test_matmul_sum(x_hbm):
    """nc_matmul with ones vector to sum over partition dim."""
    r_hbm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:128])

    ones = nl.ndarray((128, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=ones, data=ones, op0=nl.multiply, operand0=0.0, op1=nl.add, operand1=1.0
    )

    r_psum = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=r_psum, stationary=ones, moving=x)

    r = nl.ndarray((1, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r, src=r_psum)
    nisa.dma_copy(dst=r_hbm[0:1, 0:128], src=r)
    return r_hbm


@nki.jit
def test_sbuf_reduce(x_hbm):
    """tensor_reduce on SBUF with free dim size != P_MAX."""
    r_hbm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.hbm)
    # Use [128, 64] so free dim is unambiguously 64
    x = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:64])

    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r, data=x, op=nl.maximum, axis=[1])
    nisa.dma_copy(dst=r_hbm[0:128, 0:1], src=r)
    return r_hbm


tests = [
    (
        "transpose+reduce PSUM",
        test_transpose_reduce,
        torch.randn(128, 128, dtype=torch.float32),
    ),
    ("matmul ones sum", test_matmul_sum, torch.randn(128, 128, dtype=torch.bfloat16)),
    (
        "sbuf reduce [128,64]",
        test_sbuf_reduce,
        torch.randn(128, 64, dtype=torch.float32),
    ),
]

for name, fn, x in tests:
    print(f"\nTest: {name}")
    try:
        traced = torch_neuronx.trace(fn, (x,), compiler_args=["--auto-cast", "none"])
        r = traced(x)
        print(f"  PASS  shape={list(r.shape)} dtype={r.dtype}")
    except Exception as e:
        err_lines = str(e).strip().split("\n")
        relevant = [
            l.strip()
            for l in err_lines
            if "^--" in l or "error" in l.lower() or "FAIL" in l
        ]
        print(f"  FAIL  {relevant[-1] if relevant else err_lines[-1][:120]}")
