#!/usr/bin/env python3
"""Standalone correctness test for FP8 NKI GEMM kernels.

Run on a Neuron instance (trn2.3xlarge) to validate the FP8 NKI matmul
kernels (with and without double_row) against BF16 torch.matmul reference.

Step 1 of Task 011: Verify FP8 tensor pipeline through torch_neuronx.trace().

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    python test_fp8_gemm.py [--quick]

Flags:
    --quick   Only test a small subset of shapes (fast smoke test)
"""

import sys
import time
import argparse
import pathlib
import os

# NKI compiler needs this to target trn2 when compiling through torch_neuronx.trace()
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import torch
import torch_neuronx

# Suppress compile logs
import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))

from backends.NEURON.nki_kernels.matmul import (
    nki_matmul_fp8_kernel,
    nki_matmul_fp8_no_double_row_kernel,
    nki_matmul_fp8_dr_ap_kernel,
    nki_matmul_fp8_dr_dma_ap_kernel,
    nki_matmul_kernel,
)


def test_fp8_pipeline(M, K, N, fp8_dtype, kernel_fn, kernel_name):
    """Test one FP8 GEMM case: trace, run, validate against BF16 reference."""
    # Create BF16 inputs, cast to FP8
    a_t_bf16 = torch.randn(K, M, dtype=torch.bfloat16)
    b_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

    a_t_fp8 = a_t_bf16.to(fp8_dtype)
    b_fp8 = b_bf16.to(fp8_dtype)

    # Step 1: Trace with FP8 inputs
    try:
        traced = torch_neuronx.trace(
            kernel_fn,
            (a_t_fp8, b_fp8),
            compiler_args=["--auto-cast", "none"],
        )
    except Exception as e:
        return "compile_error", 0.0, 0.0, str(e)

    # Step 2: Run
    try:
        c_nki = traced(a_t_fp8, b_fp8)
    except Exception as e:
        return "runtime_error", 0.0, 0.0, str(e)

    # Step 3: BF16 reference
    a_bf16 = a_t_bf16.t().contiguous()  # [M, K]
    c_ref = torch.matmul(a_bf16, b_bf16)  # BF16 matmul

    # Step 4: Correctness
    c_ref_f32 = c_ref.to(torch.float32)
    c_nki_f32 = c_nki.to(torch.float32)

    cos_sim = torch.nn.functional.cosine_similarity(
        c_ref_f32.flatten().unsqueeze(0),
        c_nki_f32.flatten().unsqueeze(0),
    ).item()
    max_abs_err = (c_ref_f32 - c_nki_f32).abs().max().item()

    # FP8 E4M3 has 3 mantissa bits -- expect cos_sim > 0.99 (not 0.999)
    return "ok", cos_sim, max_abs_err, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="Only test a small subset of shapes"
    )
    args = parser.parse_args()

    # Test shapes
    if args.quick:
        m_values = [1, 4, 16, 128, 1024]
        kn_combos = [(4096, 4096)]
    else:
        m_values = [1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096]
        kn_combos = [(4096, 4096), (8192, 8192), (8192, 1024), (1024, 8192)]

    # Use E5M2 for all FP8 tests -- E4M3FN (PyTorch's float8_e4m3fn) is
    # rejected at HLO level (different format than NKI's float8_e4m3).
    # Both hit the same FP8 compute path on the Tensor Engine, so E5M2
    # is representative for throughput benchmarking.
    fp8_dtypes = [
        ("fp8_e5m2", torch.float8_e5m2),
    ]

    kernels = [
        ("nki_fp8_double_row", nki_matmul_fp8_kernel),
        ("nki_fp8_dr_ap_view", nki_matmul_fp8_dr_ap_kernel),
        ("nki_fp8_dr_dma_ap", nki_matmul_fp8_dr_dma_ap_kernel),
        ("nki_fp8_no_double_row", nki_matmul_fp8_no_double_row_kernel),
    ]

    total = 0
    passed = 0
    failed = 0
    compile_errors = 0
    errors = []

    # Phase 1: Basic FP8 tensor pipeline test
    log_section("Phase 1: FP8 Tensor Pipeline Verification")
    print("Testing if torch_neuronx.trace() accepts FP8 tensors...")

    for dtype_name, torch_dtype in fp8_dtypes:
        a_t = torch.randn(128, 128, dtype=torch.bfloat16).to(torch_dtype)
        b = torch.randn(128, 512, dtype=torch.bfloat16).to(torch_dtype)
        print(
            f"  {dtype_name}: a_t.dtype={a_t.dtype}, b.dtype={b.dtype}, "
            f"a_t.shape={list(a_t.shape)}, b.shape={list(b.shape)}"
        )
        try:
            traced = torch_neuronx.trace(
                nki_matmul_fp8_kernel,
                (a_t, b),
                compiler_args=["--auto-cast", "none"],
            )
            c = traced(a_t, b)
            print(
                f"  -> PASS: trace + run succeeded, output dtype={c.dtype}, "
                f"shape={list(c.shape)}"
            )
        except Exception as e:
            print(f"  -> FAIL: {type(e).__name__}: {e}")
            errors.append(f"Pipeline {dtype_name}: {e}")

    # Phase 2: Correctness across shapes
    log_section("Phase 2: Correctness Validation")

    for dtype_name, torch_dtype in fp8_dtypes:
        for kernel_name, kernel_fn in kernels:
            for K, N in kn_combos:
                for M in m_values:
                    total += 1
                    label = f"{kernel_name:30s} {dtype_name:10s} M={M:>5d} K={K} N={N}"

                    status, cos_sim, max_err, err_msg = test_fp8_pipeline(
                        M, K, N, torch_dtype, kernel_fn, kernel_name
                    )

                    if status == "ok":
                        # FP8 threshold: cos_sim > 0.99 (vs 0.999 for BF16)
                        if cos_sim > 0.99:
                            passed += 1
                            print(
                                f"  PASS {label}  cos={cos_sim:.6f}  "
                                f"max_err={max_err:.4f}"
                            )
                        else:
                            failed += 1
                            msg = (
                                f"  FAIL {label}  cos={cos_sim:.6f}  "
                                f"max_err={max_err:.4f}"
                            )
                            print(msg)
                            errors.append(msg)
                    elif status == "compile_error":
                        compile_errors += 1
                        msg = f"  CERR {label}  {err_msg[:100]}"
                        print(msg)
                        errors.append(msg)
                    else:
                        failed += 1
                        msg = f"  RERR {label}  {err_msg[:100]}"
                        print(msg)
                        errors.append(msg)

    # Summary
    log_section("Summary")
    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Compile errors: {compile_errors}")

    if errors:
        print(f"\nIssues ({len(errors)}):")
        for e in errors:
            print(f"  {e}")

    sys.exit(0 if (failed + compile_errors) == 0 else 1)


def log_section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
