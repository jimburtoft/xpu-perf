#!/usr/bin/env python3
"""Focused test: nki_matmul_fp8_dr_dma_ap_kernel (single .ap() DMA gather).

Tests the MLP-CTE-style double_row kernel that uses a single DMA with
3-level .ap() patterns on both src (HBM) and dst (SBUF) to load two
K-halves in one shot, avoiding the 2-DMA overhead.

Also benchmarks all 4 FP8 kernel variants head-to-head on one shape
(M=1024, K=4096, N=4096) for direct comparison.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    python test_dma_ap.py
"""

import sys
import os
import time
import pathlib

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import torch
import torch_neuronx

import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))

from backends.NEURON.nki_kernels.matmul import (
    nki_matmul_fp8_kernel,
    nki_matmul_fp8_no_double_row_kernel,
    nki_matmul_fp8_dr_dma_ap_kernel,
    nki_matmul_kernel,
)

KERNELS = [
    ("fp8_dr_2dma", nki_matmul_fp8_kernel),  # Original: 2 DMAs per tile
    ("fp8_dr_1dma_ap", nki_matmul_fp8_dr_dma_ap_kernel),  # NEW: single .ap() DMA
    ("fp8_no_dr", nki_matmul_fp8_no_double_row_kernel),  # FP8 baseline (no DR)
    ("bf16_nki", nki_matmul_kernel),  # BF16 baseline
]

# Test shapes -- M values that work with double_row (>= 16, %16==0)
SHAPES = [
    (128, 4096, 4096),
    (512, 4096, 4096),
    (1024, 4096, 4096),
    (128, 8192, 1024),
    (512, 8192, 1024),
    (1024, 8192, 1024),
]

NUM_WARMUP = 3
NUM_BENCH = 10


def test_and_bench(name, kernel_fn, M, K, N, is_fp8):
    """Compile, verify correctness, and benchmark one kernel."""
    # Create inputs
    a_t_bf16 = torch.randn(K, M, dtype=torch.bfloat16)
    b_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

    if is_fp8:
        a_t = a_t_bf16.to(torch.float8_e5m2)
        b = b_bf16.to(torch.float8_e5m2)
    else:
        a_t = a_t_bf16
        b = b_bf16

    # Compile
    try:
        t0 = time.time()
        traced = torch_neuronx.trace(
            kernel_fn,
            (a_t, b),
            compiler_args=["--auto-cast", "none"],
        )
        compile_s = time.time() - t0
    except Exception as e:
        return {"status": "compile_error", "error": str(e)[:200]}

    # Run + correctness
    try:
        c_nki = traced(a_t, b)
    except Exception as e:
        return {"status": "runtime_error", "error": str(e)[:200]}

    # Reference
    a_bf16 = a_t_bf16.t().contiguous()
    c_ref = torch.matmul(a_bf16, b_bf16).to(torch.float32)
    c_nki_f32 = c_nki.to(torch.float32)

    cos_sim = torch.nn.functional.cosine_similarity(
        c_ref.flatten().unsqueeze(0),
        c_nki_f32.flatten().unsqueeze(0),
    ).item()

    # Warmup
    for _ in range(NUM_WARMUP):
        _ = traced(a_t, b)

    # Benchmark
    times = []
    for _ in range(NUM_BENCH):
        t0 = time.time()
        _ = traced(a_t, b)
        t1 = time.time()
        times.append((t1 - t0) * 1e6)

    lat_us = sum(times) / len(times)
    flops = 2.0 * M * K * N
    tflops = flops / (lat_us * 1e-6) / 1e12

    return {
        "status": "ok",
        "compile_s": compile_s,
        "cos_sim": cos_sim,
        "lat_us": lat_us,
        "tflops": tflops,
        "min_us": min(times),
        "max_us": max(times),
    }


def main():
    print("=" * 80)
    print("  FP8 double_row DMA Optimization Test")
    print("=" * 80)

    results = []

    for M, K, N in SHAPES:
        print(f"\n--- M={M} K={K} N={N} ---")
        for name, kernel_fn in KERNELS:
            is_fp8 = "fp8" in name
            r = test_and_bench(name, kernel_fn, M, K, N, is_fp8)

            if r["status"] == "ok":
                print(
                    f"  {name:20s}  {r['tflops']:6.1f} TFLOPS  "
                    f"lat={r['lat_us']:8.0f}us  cos={r['cos_sim']:.6f}  "
                    f"compile={r['compile_s']:.1f}s"
                )
                r.update({"name": name, "M": M, "K": K, "N": N})
                results.append(r)
            else:
                print(
                    f"  {name:20s}  FAILED: [{r['status']}] {r.get('error', '')[:80]}"
                )

    # Summary
    print(f"\n{'=' * 80}")
    print("  SUMMARY")
    print(f"{'=' * 80}")

    for name, _ in KERNELS:
        subset = [r for r in results if r["name"] == name]
        if subset:
            peak = max(r["tflops"] for r in subset)
            mean = sum(r["tflops"] for r in subset) / len(subset)
            print(f"  {name:20s}  peak={peak:6.1f}  mean={mean:6.1f}  n={len(subset)}")
        else:
            print(f"  {name:20s}  no results")

    # Head-to-head for M=1024 K=4096 N=4096
    print(f"\n--- Head-to-head: M=1024 K=4096 N=4096 ---")
    for name, _ in KERNELS:
        match = [
            r
            for r in results
            if r["name"] == name and r["M"] == 1024 and r["K"] == 4096
        ]
        if match:
            r = match[0]
            print(f"  {name:20s}  {r['tflops']:6.1f} TFLOPS  {r['lat_us']:8.0f}us")


if __name__ == "__main__":
    main()
