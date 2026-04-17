#!/usr/bin/env python3
"""Flash Attention benchmark on Neuron (trn2).

Measures prefill and decode attention performance using:
  1. torch.nn.functional.scaled_dot_product_attention (SDPA)
     → dispatches to Neuron's built-in flash_fwd kernel
  2. NKI attention_cte kernel from nki-library (if available)

Uses torch_neuronx.trace() to compile into NEFFs, then measures
inference latency. Includes CPU<->device transfer overhead (same
for both providers, so relative comparison is valid).

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
    python -u bench_flash_attention.py [--quick] [--prefill-only] [--decode-only]
"""

import argparse
import csv
import gc
import math
import os
import sys
import time
import pathlib

import torch
import torch.nn.functional as F
import torch_neuronx

# ---- Workload definitions (from xpu-perf fa_prefill.json / fa_decode.json) ----

HEAD_CONFIGS = [
    (64, 8, 128),  # Llama-70B style: 64 Q heads, 8 KV heads (GQA 8:1), dim 128
    (8, 1, 128),  # Small model: 8 Q heads, 1 KV head (MQA), dim 128
]

PREFILL_SEQ_LENS = [
    128,
    256,
    384,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    1792,
    2048,
    2560,
    3072,
    3584,
    4096,
    6144,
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
    32768,
    40960,
    49152,
    57344,
    65536,
    81920,
    98304,
    114688,
    131072,
]

DECODE_CONFIGS = {
    "batch_sizes": [8, 16, 24, 32],
    "cache_lens": [1024, 2048, 4096, 8192],
    "q_lens": [1, 2, 3, 4],
}


# ---- SDPA Module (uses Neuron's built-in flash attention) ----


class SDPAPrefillModule(torch.nn.Module):
    """Scaled dot-product attention for prefill (batch=1, causal)."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v):
        # q: [batch, q_heads, seq_len, head_dim]
        # k: [batch, kv_heads, seq_len, head_dim]
        # v: [batch, kv_heads, seq_len, head_dim]
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)


class SDPADecodeModule(torch.nn.Module):
    """Scaled dot-product attention for decode (batch>1, with KV cache)."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v):
        # q: [batch, q_heads, q_len, head_dim]
        # k: [batch, kv_heads, kv_len, head_dim]  (kv_len = cache_len + q_len)
        # v: [batch, kv_heads, kv_len, head_dim]
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)


def compute_attention_flops(batch, q_heads, q_len, kv_len, head_dim, causal=True):
    """Compute FLOPs for attention (QK^T + softmax + PV).

    For causal attention with cache_len=0 (prefill):
      valid_elements = q_len * (q_len + 1) / 2
    For decode with cache:
      valid_elements ≈ q_len * kv_len (causal mask barely affects decode)

    Each element needs: 2*head_dim FLOPs for QK^T + 2*head_dim FLOPs for PV
    Total: 4 * q_heads * head_dim * valid_elements
    """
    if causal and q_len == kv_len:
        # Prefill: triangular mask
        valid_elements = q_len * (q_len + 1) / 2
    else:
        # Decode or prefill with cache: rectangular (causal barely affects)
        valid_elements = q_len * kv_len

    flops = 4 * batch * q_heads * head_dim * valid_elements
    return flops


def bench_traced_model(traced_model, inputs, warmup, iters):
    """Benchmark a traced Neuron model. Returns latency in microseconds."""
    for _ in range(warmup):
        _ = traced_model(*inputs)

    start = time.perf_counter_ns()
    for _ in range(iters):
        _ = traced_model(*inputs)
    end = time.perf_counter_ns()

    return (end - start) / 1e3 / iters


def bench_prefill_sdpa(q_heads, kv_heads, head_dim, seq_len, warmup, iters):
    """Benchmark SDPA prefill for one shape. Returns (latency_us, tflops, trace_time)."""
    batch = 1
    scale = head_dim ** (-0.5)

    # For GQA: expand KV heads to match Q heads via repeat_interleave
    # SDPA requires q_heads == kv_heads, so we expand K/V
    # Actually, PyTorch SDPA supports GQA natively since 2.5+ via enable_gqa=True
    # But on Neuron/XLA this may not be supported. Let's try direct GQA first,
    # fall back to expanded KV if needed.

    q = torch.randn(batch, q_heads, seq_len, head_dim, dtype=torch.bfloat16)
    k = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=torch.bfloat16)
    v = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=torch.bfloat16)

    # Expand KV heads to match Q heads for SDPA compatibility
    if q_heads != kv_heads:
        repeat_factor = q_heads // kv_heads
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    module = SDPAPrefillModule(scale)

    t0 = time.perf_counter()
    traced = torch_neuronx.trace(
        module,
        (q, k, v),
        compiler_args=["--auto-cast", "matmult"],
    )
    trace_time = time.perf_counter() - t0

    latency_us = bench_traced_model(traced, (q, k, v), warmup, iters)
    flops = compute_attention_flops(
        batch, q_heads, seq_len, seq_len, head_dim, causal=True
    )
    tflops = flops / (latency_us * 1e-6) / 1e12

    del traced
    gc.collect()
    return latency_us, tflops, trace_time


def bench_decode_sdpa(
    q_heads, kv_heads, head_dim, batch_size, cache_len, q_len, warmup, iters
):
    """Benchmark SDPA decode for one shape."""
    scale = head_dim ** (-0.5)
    kv_len = cache_len + q_len

    q = torch.randn(batch_size, q_heads, q_len, head_dim, dtype=torch.bfloat16)
    k = torch.randn(batch_size, kv_heads, kv_len, head_dim, dtype=torch.bfloat16)
    v = torch.randn(batch_size, kv_heads, kv_len, head_dim, dtype=torch.bfloat16)

    # Expand KV heads
    if q_heads != kv_heads:
        repeat_factor = q_heads // kv_heads
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)

    module = SDPADecodeModule(scale)

    t0 = time.perf_counter()
    traced = torch_neuronx.trace(
        module,
        (q, k, v),
        compiler_args=["--auto-cast", "matmult"],
    )
    trace_time = time.perf_counter() - t0

    latency_us = bench_traced_model(traced, (q, k, v), warmup, iters)
    flops = compute_attention_flops(
        batch_size, q_heads, q_len, kv_len, head_dim, causal=True
    )
    tflops = flops / (latency_us * 1e-6) / 1e12

    del traced
    gc.collect()
    return latency_us, tflops, trace_time


def main():
    parser = argparse.ArgumentParser(description="Flash Attention benchmark on Neuron")
    parser.add_argument("--quick", action="store_true", help="Small subset of shapes")
    parser.add_argument("--prefill-only", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--output", type=str, default="bench_flash_attention_results.csv"
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Max sequence length for prefill (skip larger)",
    )
    args = parser.parse_args()

    print(f"Warmup: {args.warmup}, Iters: {args.iters}", flush=True)

    if args.quick:
        head_configs = [(64, 8, 128)]
        prefill_seq_lens = [128, 512, 1024, 2048, 4096, 8192]
        decode_batch_sizes = [8]
        decode_cache_lens = [1024, 4096]
        decode_q_lens = [1]
    else:
        head_configs = HEAD_CONFIGS
        prefill_seq_lens = PREFILL_SEQ_LENS
        decode_batch_sizes = DECODE_CONFIGS["batch_sizes"]
        decode_cache_lens = DECODE_CONFIGS["cache_lens"]
        decode_q_lens = DECODE_CONFIGS["q_lens"]

    if args.max_seq_len:
        prefill_seq_lens = [s for s in prefill_seq_lens if s <= args.max_seq_len]

    results = []
    fieldnames = [
        "mode",
        "q_heads",
        "kv_heads",
        "head_dim",
        "batch_size",
        "seq_len",
        "cache_len",
        "q_len",
        "provider",
        "latency_us",
        "tflops",
        "trace_s",
    ]

    # ---- PREFILL ----
    if not args.decode_only:
        print(f"\n{'=' * 80}", flush=True)
        print("PREFILL BENCHMARK (batch=1, causal)", flush=True)
        print(f"{'=' * 80}", flush=True)

        for q_heads, kv_heads, head_dim in head_configs:
            gqa_ratio = q_heads // kv_heads
            print(
                f"\nHead config: q={q_heads}, kv={kv_heads}, dim={head_dim} (GQA {gqa_ratio}:1)",
                flush=True,
            )
            print(
                f"{'seq_len':>8s}  {'provider':>12s}  {'latency_us':>12s}  {'tflops':>9s}  {'trace_s':>8s}",
                flush=True,
            )
            print("-" * 60, flush=True)

            for seq_len in prefill_seq_lens:
                # SDPA
                try:
                    lat, tf, tr = bench_prefill_sdpa(
                        q_heads, kv_heads, head_dim, seq_len, args.warmup, args.iters
                    )
                    print(
                        f"{seq_len:>8d}  {'sdpa':>12s}  {lat:>12.1f}  {tf:>9.2f}  {tr:>8.1f}",
                        flush=True,
                    )
                    results.append(
                        {
                            "mode": "prefill",
                            "q_heads": q_heads,
                            "kv_heads": kv_heads,
                            "head_dim": head_dim,
                            "batch_size": 1,
                            "seq_len": seq_len,
                            "cache_len": 0,
                            "q_len": seq_len,
                            "provider": "sdpa",
                            "latency_us": f"{lat:.1f}",
                            "tflops": f"{tf:.2f}",
                            "trace_s": f"{tr:.1f}",
                        }
                    )
                except Exception as e:
                    print(f"{seq_len:>8d}  {'sdpa':>12s}  ERROR: {e}", flush=True)
                    results.append(
                        {
                            "mode": "prefill",
                            "q_heads": q_heads,
                            "kv_heads": kv_heads,
                            "head_dim": head_dim,
                            "batch_size": 1,
                            "seq_len": seq_len,
                            "cache_len": 0,
                            "q_len": seq_len,
                            "provider": "sdpa",
                            "latency_us": "",
                            "tflops": "",
                            "trace_s": "",
                        }
                    )

    # ---- DECODE ----
    if not args.prefill_only:
        print(f"\n{'=' * 80}", flush=True)
        print("DECODE BENCHMARK (batch>1, with KV cache)", flush=True)
        print(f"{'=' * 80}", flush=True)

        for q_heads, kv_heads, head_dim in head_configs:
            gqa_ratio = q_heads // kv_heads
            print(
                f"\nHead config: q={q_heads}, kv={kv_heads}, dim={head_dim} (GQA {gqa_ratio}:1)",
                flush=True,
            )
            print(
                f"{'batch':>6s}  {'cache':>6s}  {'q_len':>6s}  {'provider':>12s}  "
                f"{'latency_us':>12s}  {'tflops':>9s}  {'trace_s':>8s}",
                flush=True,
            )
            print("-" * 70, flush=True)

            for batch_size in decode_batch_sizes:
                for cache_len in decode_cache_lens:
                    for q_len in decode_q_lens:
                        try:
                            lat, tf, tr = bench_decode_sdpa(
                                q_heads,
                                kv_heads,
                                head_dim,
                                batch_size,
                                cache_len,
                                q_len,
                                args.warmup,
                                args.iters,
                            )
                            print(
                                f"{batch_size:>6d}  {cache_len:>6d}  {q_len:>6d}  {'sdpa':>12s}  "
                                f"{lat:>12.1f}  {tf:>9.2f}  {tr:>8.1f}",
                                flush=True,
                            )
                            results.append(
                                {
                                    "mode": "decode",
                                    "q_heads": q_heads,
                                    "kv_heads": kv_heads,
                                    "head_dim": head_dim,
                                    "batch_size": batch_size,
                                    "seq_len": cache_len + q_len,
                                    "cache_len": cache_len,
                                    "q_len": q_len,
                                    "provider": "sdpa",
                                    "latency_us": f"{lat:.1f}",
                                    "tflops": f"{tf:.2f}",
                                    "trace_s": f"{tr:.1f}",
                                }
                            )
                        except Exception as e:
                            print(
                                f"{batch_size:>6d}  {cache_len:>6d}  {q_len:>6d}  {'sdpa':>12s}  "
                                f"ERROR: {e}",
                                flush=True,
                            )

    # Write CSV
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults written to {args.output}", flush=True)

    # Summary
    prefill_results = [r for r in results if r["mode"] == "prefill" and r["tflops"]]
    decode_results = [r for r in results if r["mode"] == "decode" and r["tflops"]]

    if prefill_results:
        tflops_vals = [float(r["tflops"]) for r in prefill_results]
        print(f"\nPrefill SDPA summary:", flush=True)
        print(f"  Cases: {len(tflops_vals)}", flush=True)
        print(f"  Peak TFLOPS: {max(tflops_vals):.2f}", flush=True)
        print(f"  Min TFLOPS: {min(tflops_vals):.2f}", flush=True)

    if decode_results:
        tflops_vals = [float(r["tflops"]) for r in decode_results]
        print(f"\nDecode SDPA summary:", flush=True)
        print(f"  Cases: {len(tflops_vals)}", flush=True)
        print(f"  Peak TFLOPS: {max(tflops_vals):.2f}", flush=True)


if __name__ == "__main__":
    main()
