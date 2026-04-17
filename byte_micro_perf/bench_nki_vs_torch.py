#!/usr/bin/env python3
"""Head-to-head benchmark: NKI matmul kernel vs torch.matmul on Neuron.

Uses torch_neuronx.trace() to compile both kernels into NEFFs, then
measures inference latency. This avoids the NKI recompilation issue
where nki.jit + XLA retraces the kernel on every mark_step.

NOTE: torch_neuronx.trace uses CPU tensors and includes CPU<->device
transfer. Since BOTH providers have the same transfer overhead, the
relative comparison (speedup) is valid. Absolute TFLOPS numbers will
be lower than on-device XLA benchmarks.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
    python -u bench_nki_vs_torch.py [--quick] [--warmup 5] [--iters 20]

Output:
    Writes CSV to bench_nki_vs_torch_results.csv and prints summary.
"""

import argparse
import csv
import gc
import os
import sys
import time
import pathlib

import torch
import torch_neuronx

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))

from backends.NEURON.nki_kernels.matmul import nki_matmul_kernel

# All shapes from the xpu-perf GEMM workload
KN_COMBOS = [
    (4096, 4096),
    (8192, 8192),
    (8192, 1024),
    (1024, 8192),
]

ALL_M_VALUES = [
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

DTYPES = ["bfloat16", "float16", "float32"]


class TorchMatmulModule(torch.nn.Module):
    """Wrapper for torch.matmul as a traceable Module."""

    def forward(self, a, b):
        return torch.matmul(a, b)


class NKIMatmulModule(torch.nn.Module):
    """Wrapper for NKI matmul kernel as a traceable Module.

    Takes a_t [K, M] and b [K, N], returns c [M, N].
    """

    def forward(self, a_t, b):
        return nki_matmul_kernel(a_t, b)


def compute_tflops(M, K, N, latency_us):
    """Compute TFLOPS from GEMM dimensions and latency."""
    flops = 2 * M * K * N
    tflops = flops / (latency_us * 1e-6) / 1e12
    return tflops


def bench_traced_model(traced_model, inputs, warmup, iters):
    """Benchmark a traced Neuron model.

    Returns latency in microseconds (average of timed iterations).
    """
    # Warmup — first call loads NEFF to device
    for _ in range(warmup):
        _ = traced_model(*inputs)

    # Timed iterations
    start = time.perf_counter_ns()
    for _ in range(iters):
        _ = traced_model(*inputs)
    end = time.perf_counter_ns()

    latency_us = (end - start) / 1e3 / iters
    return latency_us


def trace_with_retry(module, example_inputs, compiler_args, max_retries=2):
    """Trace a module with retries on failure."""
    for attempt in range(max_retries + 1):
        try:
            traced = torch_neuronx.trace(
                module,
                example_inputs,
                compiler_args=compiler_args,
            )
            return traced
        except Exception as e:
            if attempt < max_retries:
                print(f"    Trace failed (attempt {attempt + 1}): {e}", flush=True)
                gc.collect()
                time.sleep(1)
            else:
                raise


def main():
    parser = argparse.ArgumentParser(description="NKI vs torch.matmul benchmark")
    parser.add_argument(
        "--quick", action="store_true", help="Small subset of shapes for quick test"
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="Warmup iterations (default: 5)"
    )
    parser.add_argument(
        "--iters", type=int, default=20, help="Timed iterations (default: 20)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="bench_nki_vs_torch_results.csv",
        help="Output CSV file",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help="Only benchmark this dtype (e.g. bfloat16)",
    )
    parser.add_argument(
        "--skip-torch", action="store_true", help="Skip torch.matmul (only run NKI)"
    )
    parser.add_argument(
        "--skip-nki", action="store_true", help="Skip NKI kernel (only run torch)"
    )
    parser.add_argument(
        "--max-m", type=int, default=None, help="Max M value to benchmark (skip larger)"
    )
    args = parser.parse_args()

    compiler_args = ["--auto-cast", "matmult"]

    print(f"Warmup: {args.warmup}, Iters: {args.iters}", flush=True)
    print(f"Compiler args: {compiler_args}", flush=True)

    if args.quick:
        m_values = [1, 4, 16, 64, 128, 512, 1024, 4096]
        kn_combos = [(4096, 4096), (8192, 1024)]
        dtypes = ["bfloat16"]
    else:
        m_values = ALL_M_VALUES
        kn_combos = KN_COMBOS
        dtypes = [args.dtype] if args.dtype else DTYPES

    if args.max_m:
        m_values = [m for m in m_values if m <= args.max_m]

    results = []
    total_cases = len(dtypes) * len(kn_combos) * len(m_values)
    case_num = 0

    fieldnames = [
        "dtype",
        "M",
        "K",
        "N",
        "torch_latency_us",
        "torch_tflops",
        "nki_latency_us",
        "nki_tflops",
        "speedup",
        "torch_trace_s",
        "nki_trace_s",
    ]

    print(f"\nTotal cases: {total_cases}", flush=True)
    print(
        f"{'dtype':>8s}  {'M':>6s}  {'K':>5s}  {'N':>5s}  "
        f"{'torch_us':>10s}  {'torch_TF':>9s}  "
        f"{'nki_us':>10s}  {'nki_TF':>9s}  "
        f"{'speedup':>8s}  "
        f"{'tr_torch':>8s}  {'tr_nki':>8s}",
        flush=True,
    )
    print("-" * 115, flush=True)

    for dtype in dtypes:
        torch_dtype = getattr(torch, dtype)
        for K, N in kn_combos:
            for M in m_values:
                case_num += 1

                # Create CPU inputs
                a_cpu = torch.randn(M, K, dtype=torch_dtype)
                b_cpu = torch.randn(K, N, dtype=torch_dtype)
                a_t_cpu = a_cpu.t().contiguous()  # [K, M] for NKI

                row = {"dtype": dtype, "M": M, "K": K, "N": N}

                # === torch.matmul ===
                torch_lat = None
                torch_tf = None
                torch_trace_time = None
                if not args.skip_torch:
                    try:
                        t0 = time.perf_counter()
                        traced_torch = trace_with_retry(
                            TorchMatmulModule(),
                            (a_cpu, b_cpu),
                            compiler_args,
                        )
                        torch_trace_time = time.perf_counter() - t0

                        torch_lat = bench_traced_model(
                            traced_torch,
                            (a_cpu, b_cpu),
                            args.warmup,
                            args.iters,
                        )
                        torch_tf = compute_tflops(M, K, N, torch_lat)
                        del traced_torch
                    except Exception as e:
                        print(f"  torch ERROR: {e}", flush=True)

                # === NKI kernel ===
                nki_lat = None
                nki_tf = None
                nki_trace_time = None
                if not args.skip_nki:
                    try:
                        t0 = time.perf_counter()
                        traced_nki = trace_with_retry(
                            NKIMatmulModule(),
                            (a_t_cpu, b_cpu),
                            compiler_args,
                        )
                        nki_trace_time = time.perf_counter() - t0

                        nki_lat = bench_traced_model(
                            traced_nki,
                            (a_t_cpu, b_cpu),
                            args.warmup,
                            args.iters,
                        )
                        nki_tf = compute_tflops(M, K, N, nki_lat)
                        del traced_nki
                    except Exception as e:
                        print(f"  nki ERROR: {e}", flush=True)

                # Speedup
                speedup = None
                if torch_lat and nki_lat and torch_lat > 0 and nki_lat > 0:
                    speedup = torch_lat / nki_lat

                row["torch_latency_us"] = f"{torch_lat:.2f}" if torch_lat else ""
                row["torch_tflops"] = f"{torch_tf:.2f}" if torch_tf else ""
                row["nki_latency_us"] = f"{nki_lat:.2f}" if nki_lat else ""
                row["nki_tflops"] = f"{nki_tf:.2f}" if nki_tf else ""
                row["speedup"] = f"{speedup:.3f}" if speedup else ""
                row["torch_trace_s"] = (
                    f"{torch_trace_time:.1f}" if torch_trace_time else ""
                )
                row["nki_trace_s"] = f"{nki_trace_time:.1f}" if nki_trace_time else ""

                # Print row
                ts = lambda v, fmt: f"{v:{fmt}}" if v is not None else "N/A"
                print(
                    f"{dtype:>8s}  {M:>6d}  {K:>5d}  {N:>5d}  "
                    f"{ts(torch_lat, '>10.2f')}  {ts(torch_tf, '>9.2f')}  "
                    f"{ts(nki_lat, '>10.2f')}  {ts(nki_tf, '>9.2f')}  "
                    f"{ts(speedup, '>7.3f')}x  "
                    f"{ts(torch_trace_time, '>7.1f')}s  "
                    f"{ts(nki_trace_time, '>6.1f')}s  "
                    f"[{case_num}/{total_cases}]",
                    flush=True,
                )

                results.append(row)
                del a_cpu, b_cpu, a_t_cpu
                gc.collect()

    # Write CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults written to {args.output}", flush=True)
    print_summary(results)


def print_summary(results):
    """Print summary statistics."""
    if not results:
        return

    speedups = [float(r["speedup"]) for r in results if r["speedup"]]
    if not speedups:
        print("No speedup data available.", flush=True)
        return

    import statistics

    print(f"\nSpeedup summary (NKI vs torch.matmul):", flush=True)
    print(f"  Cases with data: {len(speedups)}", flush=True)
    print(f"  Mean speedup: {statistics.mean(speedups):.3f}x", flush=True)
    print(f"  Median speedup: {statistics.median(speedups):.3f}x", flush=True)
    print(f"  Min speedup: {min(speedups):.3f}x", flush=True)
    print(f"  Max speedup: {max(speedups):.3f}x", flush=True)

    # Breakdown by M range
    for label, low, high in [
        ("Small M (<128)", 0, 127),
        ("Medium M (128-1024)", 128, 1024),
        ("Large M (>1024)", 1025, 999999),
    ]:
        subset = [
            float(r["speedup"])
            for r in results
            if r["speedup"] and low <= int(r["M"]) <= high
        ]
        if subset:
            print(
                f"  {label}: mean={statistics.mean(subset):.3f}x, "
                f"median={statistics.median(subset):.3f}x, n={len(subset)}",
                flush=True,
            )

    # Win/loss
    wins = sum(1 for s in speedups if s > 1.0)
    losses = sum(1 for s in speedups if s < 1.0)
    ties = sum(1 for s in speedups if s == 1.0)
    print(f"  NKI faster: {wins}, torch faster: {losses}, tied: {ties}", flush=True)

    # Trace time comparison
    torch_times = [float(r["torch_trace_s"]) for r in results if r["torch_trace_s"]]
    nki_times = [float(r["nki_trace_s"]) for r in results if r["nki_trace_s"]]
    if torch_times and nki_times:
        print(f"\nCompilation time:", flush=True)
        print(
            f"  torch.matmul avg trace: {statistics.mean(torch_times):.1f}s", flush=True
        )
        print(f"  NKI kernel avg trace: {statistics.mean(nki_times):.1f}s", flush=True)


if __name__ == "__main__":
    main()
