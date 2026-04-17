#!/usr/bin/env python3
"""Standalone correctness test for the NKI GEMM kernel.

Run on a Neuron instance (trn2.3xlarge) to validate the NKI matmul kernel
against torch.matmul for all shapes in the xpu-perf benchmark workload.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    python test_nki_gemm.py [--quick]

Flags:
    --quick   Only test a small subset of shapes (fast smoke test)
"""

import sys
import time
import argparse

import torch
import torch_xla.core.xla_model as xm

# Add the project root so we can import the kernel
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))

from backends.NEURON.nki_kernels.matmul import nki_matmul_kernel


def test_matmul(M, K, N, dtype, device, atol=None, rtol=None):
    """Test NKI matmul kernel against torch.matmul for one shape."""
    torch_dtype = getattr(torch, dtype)

    # Create random inputs on XLA device
    a = torch.randn(M, K, dtype=torch_dtype, device=device)
    b = torch.randn(K, N, dtype=torch_dtype, device=device)
    c_nki = torch.zeros(M, N, dtype=torch_dtype, device=device)

    # Transpose A for the NKI kernel
    a_t = a.t().contiguous()  # [K, M]

    # Reference: torch.matmul
    xm.mark_step()
    xm.wait_device_ops()
    c_ref = torch.matmul(a, b)
    xm.mark_step()
    xm.wait_device_ops()

    # NKI kernel
    nki_matmul_kernel(a_t, b, c_nki)
    xm.mark_step()
    xm.wait_device_ops()

    # Move to CPU for comparison
    c_ref_cpu = c_ref.cpu()
    c_nki_cpu = c_nki.cpu()

    # Compute metrics
    max_abs_err = (c_ref_cpu - c_nki_cpu).abs().max().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        c_ref_cpu.flatten().float().unsqueeze(0),
        c_nki_cpu.flatten().float().unsqueeze(0),
    ).item()

    # Default tolerances based on dtype
    if atol is None:
        if dtype in ("float32",):
            atol = 1e-3
        else:
            atol = 1e-1  # fp16/bf16 accumulation differences
    if rtol is None:
        rtol = 1e-2

    # Check cosine similarity (more robust than element-wise for large reductions)
    passed = cos_sim > 0.999

    return passed, max_abs_err, cos_sim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="Only test a small subset of shapes"
    )
    args = parser.parse_args()

    device = xm.xla_device()
    print(f"Device: {device}")

    # All dtypes we support
    dtypes = ["float32", "float16", "bfloat16"]

    # All K,N combos from workload
    kn_combos = [(4096, 4096), (8192, 8192), (8192, 1024), (1024, 8192)]

    # M values from workload
    all_m_values = [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        768,
        896,
        1024,
        1152,
        1280,
        1408,
        1536,
        1664,
        1792,
        1920,
        2048,
        2176,
        2304,
        2432,
        2560,
        2688,
        2816,
        2944,
        3072,
        3200,
        3328,
        3456,
        3584,
        3712,
        3840,
        3968,
        4096,
        8192,
        10240,
        12288,
        14336,
        16384,
        18432,
        20480,
        22528,
        24576,
        26624,
        28672,
        30720,
        32768,
    ]

    if args.quick:
        # Smoke test: small subset covering edge cases
        m_values = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
        kn_combos = [(4096, 4096), (8192, 1024)]
        dtypes = ["bfloat16", "float16"]
    else:
        m_values = all_m_values

    total = 0
    passed = 0
    failed = 0
    errors = []

    for dtype in dtypes:
        for K, N in kn_combos:
            for M in m_values:
                total += 1
                label = f"M={M:>5d} K={K} N={N} {dtype:>8s}"
                try:
                    ok, max_err, cos_sim = test_matmul(M, K, N, dtype, device)
                    if ok:
                        passed += 1
                        print(
                            f"  PASS {label}  max_err={max_err:.6f}  cos_sim={cos_sim:.6f}"
                        )
                    else:
                        failed += 1
                        msg = f"  FAIL {label}  max_err={max_err:.6f}  cos_sim={cos_sim:.6f}"
                        print(msg)
                        errors.append(msg)
                except Exception as e:
                    failed += 1
                    msg = f"  ERROR {label}  {type(e).__name__}: {e}"
                    print(msg)
                    errors.append(msg)

    print(f"\n{'=' * 60}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print(f"\nFailures:")
        for e in errors:
            print(e)

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
