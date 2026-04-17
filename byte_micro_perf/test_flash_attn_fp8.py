#!/usr/bin/env python3
"""Test and benchmark: NKI Flash Attention (baseline vs optimized, BF16 vs FP8).

Tests correctness against PyTorch SDPA reference and benchmarks throughput.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    python test_flash_attn_fp8.py [--quick] [--opt-only] [--baseline-only]
"""

import sys
import os
import time
import argparse
import pathlib
import math

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import torch
import torch_neuronx

import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))

from backends.NEURON.nki_kernels.flash_attention import (
    nki_flash_attn_bf16,
    nki_flash_attn_fp8,
    nki_flash_attn_bf16_opt,
    nki_flash_attn_fp8_opt,
    nki_flash_attn_bf16_pipe,
    nki_flash_attn_bf16_pipe_opt,
)


def sdpa_reference(Q, K, V):
    """PyTorch SDPA reference (non-causal, single head)."""
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    S = torch.matmul(Q, K.transpose(-2, -1)) * scale
    P = torch.softmax(S, dim=-1)
    O = torch.matmul(P, V)
    return O


def trace_kernel(kernel_fn, args, name):
    """Trace an NKI kernel, return (traced, compile_time) or (None, error)."""
    try:
        t0 = time.time()
        traced = torch_neuronx.trace(
            kernel_fn,
            args,
            compiler_args=["--auto-cast", "none"],
        )
        compile_s = time.time() - t0
        return traced, compile_s
    except Exception as e:
        return None, str(e)[:200]


def test_one(
    kernel_fn,
    kernel_name,
    seqlen_q,
    seqlen_kv,
    d_head,
    is_fp8_v,
    v_transposed,
    is_pipelined=False,
):
    """Test one kernel configuration: trace, run, validate, benchmark.

    Args:
        v_transposed: If True, V is passed as [d, kv] (baseline).
                      If False, V is passed as [kv, d] (optimized).
        is_pipelined: If True, kernel takes only (Q_t, K_t, V) and outputs [seqlen_q, d].
    """
    # Create inputs (bf16)
    Q_bf16 = torch.randn(seqlen_q, d_head, dtype=torch.bfloat16)
    K_bf16 = torch.randn(seqlen_kv, d_head, dtype=torch.bfloat16)
    V_bf16 = torch.randn(seqlen_kv, d_head, dtype=torch.bfloat16)

    # Transpose Q, K for kernel: [d, seqlen]
    Q_t = Q_bf16.t().contiguous()
    K_t = K_bf16.t().contiguous()

    # V layout depends on kernel variant
    if v_transposed:
        # Baseline: V as [d, kv]
        if is_fp8_v:
            V_input = V_bf16.t().contiguous().to(torch.float8_e5m2)
        else:
            V_input = V_bf16.t().contiguous()
    else:
        # Optimized: V as [kv, d] (no transpose)
        if is_fp8_v:
            V_input = V_bf16.contiguous().to(torch.float8_e5m2)
        else:
            V_input = V_bf16.contiguous()

    if is_pipelined:
        # Pipelined kernel: only 3 inputs, no accumulator init tensors
        trace_args = (Q_t, K_t, V_input)
    else:
        # Init tensors for accumulators
        Q_TILE = 128
        neg_inf = torch.full((Q_TILE, 1), -65504.0, dtype=torch.float32)
        zeros_small = torch.zeros((Q_TILE, 1), dtype=torch.float32)
        zeros_large = torch.zeros((Q_TILE, d_head), dtype=torch.float32)
        trace_args = (Q_t, K_t, V_input, neg_inf, zeros_small, zeros_large)

    # Trace
    traced, result = trace_kernel(kernel_fn, trace_args, kernel_name)
    if traced is None:
        return {"status": "compile_error", "error": result}

    compile_s = result

    # Run
    try:
        output = traced(*trace_args)
    except Exception as e:
        return {"status": "runtime_error", "error": str(e)[:200]}

    # Transpose output back to [seqlen_q, d] if needed
    if is_pipelined:
        # Output is already [seqlen_q, d]
        o_nki = output.contiguous().to(torch.float32)
    else:
        # Output is [d, seqlen_q] -- transpose
        o_nki = output.t().contiguous().to(torch.float32)

    # Reference
    o_ref = sdpa_reference(
        Q_bf16.to(torch.float32),
        K_bf16.to(torch.float32),
        V_bf16.to(torch.float32),
    )

    # Correctness
    cos_sim = torch.nn.functional.cosine_similarity(
        o_ref.flatten().unsqueeze(0),
        o_nki.flatten().unsqueeze(0),
    ).item()
    max_abs_err = (o_ref - o_nki).abs().max().item()

    # Warmup
    for _ in range(3):
        _ = traced(*trace_args)

    # Benchmark
    NUM_RUNS = 10
    times = []
    for _ in range(NUM_RUNS):
        t0 = time.time()
        _ = traced(*trace_args)
        t1 = time.time()
        times.append((t1 - t0) * 1e6)

    lat_us = sum(times) / len(times)

    # Standard attention FLOPS = 4 * seqlen_q * seqlen_kv * d_head
    flops = 4.0 * seqlen_q * seqlen_kv * d_head
    tflops = flops / (lat_us * 1e-6) / 1e12

    return {
        "status": "ok",
        "compile_s": compile_s,
        "cos_sim": cos_sim,
        "max_abs_err": max_abs_err,
        "lat_us": lat_us,
        "tflops": tflops,
        "min_us": min(times),
        "max_us": max(times),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--opt-only", action="store_true", help="Only test optimized kernels"
    )
    parser.add_argument(
        "--baseline-only", action="store_true", help="Only test baseline kernels"
    )
    parser.add_argument(
        "--pipe-only", action="store_true", help="Only test pipelined kernels (v3 + v4)"
    )
    args = parser.parse_args()

    D_HEAD = 128  # fixed

    if args.quick:
        shapes = [
            (128, 128),
            (128, 512),
            (128, 1024),
        ]
    else:
        shapes = [
            (128, 128),
            (128, 256),
            (128, 512),
            (128, 1024),
            (128, 2048),
            (256, 256),
            (256, 1024),
            (256, 2048),
            (512, 512),
            (512, 1024),
            (512, 2048),
            (1024, 1024),
            (1024, 2048),
            (1024, 4096),
        ]

    # (name, kernel_fn, is_fp8_v, v_transposed, is_pipelined)
    all_kernels = [
        ("bf16_baseline", nki_flash_attn_bf16, False, True, False),
        ("fp8_baseline", nki_flash_attn_fp8, True, True, False),
        ("bf16_opt", nki_flash_attn_bf16_opt, False, False, False),
        ("fp8_opt", nki_flash_attn_fp8_opt, True, False, False),
        ("bf16_pipe", nki_flash_attn_bf16_pipe, False, False, True),
        ("bf16_pipe_opt", nki_flash_attn_bf16_pipe_opt, False, False, True),
    ]

    if args.opt_only:
        kernels = [k for k in all_kernels if "opt" in k[0]]
    elif args.baseline_only:
        kernels = [k for k in all_kernels if "baseline" in k[0]]
    elif args.pipe_only:
        kernels = [k for k in all_kernels if "pipe" in k[0]]
    else:
        kernels = all_kernels

    print("=" * 100)
    print("  NKI Flash Attention: Baseline vs Optimized (BF16 + FP8)")
    print("=" * 100)
    print(f"  d_head={D_HEAD}, shapes={len(shapes)}, kernels={[k[0] for k in kernels]}")

    results = []

    for seqlen_q, seqlen_kv in shapes:
        print(f"\n--- seqlen_q={seqlen_q} seqlen_kv={seqlen_kv} d={D_HEAD} ---")
        for name, kernel_fn, is_fp8_v, v_transposed, is_pipelined in kernels:
            # Pipelined kernel requires seqlen_kv to be multiple of 128
            if is_pipelined and seqlen_kv % 128 != 0:
                print(f"  {name:18s}  SKIPPED (seqlen_kv not multiple of 128)")
                continue
            r = test_one(
                kernel_fn,
                name,
                seqlen_q,
                seqlen_kv,
                D_HEAD,
                is_fp8_v,
                v_transposed,
                is_pipelined=is_pipelined,
            )

            if r["status"] == "ok":
                print(
                    f"  {name:18s}  {r['tflops']:6.2f} TFLOPS  "
                    f"lat={r['lat_us']:8.0f}us  cos={r['cos_sim']:.6f}  "
                    f"err={r['max_abs_err']:.4f}  compile={r['compile_s']:.1f}s"
                )
                r.update({"name": name, "seqlen_q": seqlen_q, "seqlen_kv": seqlen_kv})
                results.append(r)
            else:
                print(f"  {name:18s}  FAILED [{r['status']}] {r.get('error', '')[:80]}")

    # Summary
    print(f"\n{'=' * 100}")
    print("  SUMMARY")
    print(f"{'=' * 100}")

    for name, _, _, _, _ in kernels:
        subset = [r for r in results if r["name"] == name]
        if subset:
            peak = max(r["tflops"] for r in subset)
            mean = sum(r["tflops"] for r in subset) / len(subset)
            avg_cos = sum(r["cos_sim"] for r in subset) / len(subset)
            max_err = max(r["max_abs_err"] for r in subset)
            print(
                f"  {name:18s}  peak={peak:6.2f}  mean={mean:6.2f}  "
                f"avg_cos={avg_cos:.6f}  worst_err={max_err:.4f}  n={len(subset)}"
            )

    # Speedup comparisons: opt vs baseline
    print(f"\n--- Optimized vs Baseline speedup ---")
    pairs = [
        ("bf16_baseline", "bf16_opt"),
        ("fp8_baseline", "fp8_opt"),
        ("bf16_baseline", "bf16_pipe"),
        ("bf16_pipe", "bf16_pipe_opt"),
    ]
    for base_name, opt_name in pairs:
        print(f"\n  {opt_name} vs {base_name}:")
        for seqlen_q, seqlen_kv in shapes:
            base = [
                r
                for r in results
                if r["name"] == base_name
                and r["seqlen_q"] == seqlen_q
                and r["seqlen_kv"] == seqlen_kv
            ]
            opt = [
                r
                for r in results
                if r["name"] == opt_name
                and r["seqlen_q"] == seqlen_q
                and r["seqlen_kv"] == seqlen_kv
            ]
            if base and opt:
                speedup = (
                    opt[0]["tflops"] / base[0]["tflops"] if base[0]["tflops"] > 0 else 0
                )
                cos_delta = opt[0]["cos_sim"] - base[0]["cos_sim"]
                print(
                    f"    q={seqlen_q:4d} kv={seqlen_kv:4d}  "
                    f"base={base[0]['tflops']:5.2f}  opt={opt[0]['tflops']:5.2f}  "
                    f"speedup={speedup:.2f}x  cos_delta={cos_delta:+.6f}"
                )


if __name__ == "__main__":
    main()
