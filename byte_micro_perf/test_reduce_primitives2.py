"""Test NKI reduction primitives -- axis format and op variants."""

import nki
import nki.language as nl
import nki.isa as nisa
import torch
import torch_neuronx
import os

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)


# Test various axis formats
@nki.jit
def test_axis_int(x_hbm):
    r_hbm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:64])
    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r, data=x, op=nl.add, axis=1)  # int not list
    nisa.dma_copy(dst=r_hbm[0:128, 0:1], src=r)
    return r_hbm


@nki.jit
def test_axis_tuple(x_hbm):
    r_hbm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:64])
    r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r, data=x, op=nl.add, axis=(1,))  # tuple
    nisa.dma_copy(dst=r_hbm[0:128, 0:1], src=r)
    return r_hbm


# Test using nl.ndarray slice indexing to create the ones vector properly
@nki.jit
def test_matmul_ones_v2(x_hbm, ones_hbm):
    """Pass ones vector from host instead of creating in kernel."""
    r_hbm = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.hbm)
    x = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=x_hbm[0:128, 0:128])

    ones = nl.ndarray((128, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ones, src=ones_hbm[0:128, 0:1])

    r_psum = nl.ndarray((1, 128), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=r_psum, stationary=ones, moving=x)

    r = nl.ndarray((1, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r, src=r_psum)
    nisa.dma_copy(dst=r_hbm[0:1, 0:128], src=r)
    return r_hbm


# Test: use nl.load / nl.store high-level API
@nki.jit
def test_hl_reduce(x_hbm):
    """Use high-level nl API for load/reduce/store."""
    r_hbm = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.hbm)

    # Load x
    x = nl.load(x_hbm[0:128, 0:64])

    # Use nl.sum or equivalent
    r = nl.sum(x, axis=[1], keepdims=True)

    nl.store(r_hbm[0:128, 0:1], value=r)
    return r_hbm


tests = [
    ("axis=int(1)", test_axis_int, (torch.randn(128, 64, dtype=torch.float32),)),
    ("axis=tuple(1,)", test_axis_tuple, (torch.randn(128, 64, dtype=torch.float32),)),
    (
        "matmul ones from host",
        test_matmul_ones_v2,
        (
            torch.randn(128, 128, dtype=torch.bfloat16),
            torch.ones(128, 1, dtype=torch.bfloat16),
        ),
    ),
    ("hl nl.sum", test_hl_reduce, (torch.randn(128, 64, dtype=torch.float32),)),
]

for name, fn, args in tests:
    print(f"\nTest: {name}")
    try:
        traced = torch_neuronx.trace(fn, args, compiler_args=["--auto-cast", "none"])
        r = traced(*args)
        print(f"  PASS  shape={list(r.shape)} dtype={r.dtype}")
    except Exception as e:
        err_lines = str(e).strip().split("\n")
        relevant = [l.strip() for l in err_lines if "^--" in l]
        print(f"  FAIL  {relevant[-1] if relevant else err_lines[-1][:120]}")
