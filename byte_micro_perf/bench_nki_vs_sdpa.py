#!/usr/bin/env python3
"""Head-to-head: NKI multi-head flash attention vs compiled SDPA.

Both kernels run on a single NeuronCore with identical shapes.
Non-causal attention for fair comparison (NKI kernel is non-causal).

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    python bench_nki_vs_sdpa.py [--quick]
"""

import sys
import os
import time
import argparse
import pathlib
import math

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import torch
import torch.nn.functional as F
import torch_neuronx

import logging

logging.getLogger("Neuron").setLevel(logging.WARNING)

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[0]))


class SDPAModule(torch.nn.Module):
    """Non-causal SDPA for fair comparison with NKI kernel."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, q, k, v):
        # q, k, v: [batch, heads, seq_len, head_dim]
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=self.scale
        )


def bench_sdpa(num_heads, seqlen, d_head, warmup=3, iters=10):
    """Benchmark compiled SDPA. Returns (latency_us, tflops, compile_s)."""
    batch = 1
    scale = d_head ** (-0.5)

    q = torch.randn(batch, num_heads, seqlen, d_head, dtype=torch.bfloat16)
    k = torch.randn(batch, num_heads, seqlen, d_head, dtype=torch.bfloat16)
    v = torch.randn(batch, num_heads, seqlen, d_head, dtype=torch.bfloat16)

    module = SDPAModule(scale)

    try:
        t0 = time.time()
        traced = torch_neuronx.trace(
            module,
            (q, k, v),
            compiler_args=["--auto-cast", "none"],
        )
        compile_s = time.time() - t0
    except Exception as e:
        return None, None, str(e)[:200]

    # Run once to verify
    try:
        output = traced(q, k, v)
    except Exception as e:
        return None, None, f"runtime: {str(e)[:200]}"

    # Warmup
    for _ in range(warmup):
        _ = traced(q, k, v)

    # Benchmark
    times = []
    for _ in range(iters):
        t0 = time.time()
        _ = traced(q, k, v)
        t1 = time.time()
        times.append((t1 - t0) * 1e6)

    lat_us = sum(times) / len(times)

    # Non-causal attention FLOPS: 4 * batch * heads * seq^2 * d
    flops = 4.0 * batch * num_heads * seqlen * seqlen * d_head
    tflops = flops / (lat_us * 1e-6) / 1e12

    # Reference for correctness
    o_ref = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=False, scale=scale
    )
    cos_sim = torch.nn.functional.cosine_similarity(
        o_ref.flatten().unsqueeze(0),
        output.float().flatten().unsqueeze(0),
    ).item()

    del traced
    return lat_us, tflops, compile_s, cos_sim


def bench_nki_mh(num_heads, seqlen, d_head, warmup=3, iters=10):
    """Benchmark NKI v5 multi-head kernel (single NEFF, head loop inside NKI).

    Falls back to Python-loop approach if v5 compilation fails.
    """
    from backends.NEURON.nki_kernels.flash_attention import nki_flash_attn_bf16_pipe_mh

    # Multi-head inputs: q_t[H, d, seq], k_t[H, d, seq], v[H, seq, d]
    Q_bf16 = torch.randn(num_heads, seqlen, d_head, dtype=torch.bfloat16)
    K_bf16 = torch.randn(num_heads, seqlen, d_head, dtype=torch.bfloat16)
    V_bf16 = torch.randn(num_heads, seqlen, d_head, dtype=torch.bfloat16)

    q_t = Q_bf16.permute(0, 2, 1).contiguous()  # [H, d, seq]
    k_t = K_bf16.permute(0, 2, 1).contiguous()  # [H, d, seq]
    v = V_bf16.contiguous()  # [H, seq, d]

    try:
        t0 = time.time()
        traced = torch_neuronx.trace(
            nki_flash_attn_bf16_pipe_mh,
            (q_t, k_t, v),
            compiler_args=["--auto-cast", "none"],
        )
        compile_s = time.time() - t0
        use_v5 = True
        print(f"    [NKI v5 compiled in {compile_s:.1f}s]")
    except Exception as e:
        err_msg = str(e)
        print(f"    [NKI v5 compile FAILED: {err_msg[:120]}]")
        print(f"    [Falling back to Python-loop approach]")
        use_v5 = False

    if not use_v5:
        return _bench_nki_mh_pyloop(
            num_heads, seqlen, d_head, Q_bf16, K_bf16, V_bf16, warmup, iters
        )

    # Run once to verify
    try:
        output = traced(q_t, k_t, v)  # [H, seq, d]
    except Exception as e:
        print(f"    [NKI v5 runtime FAILED: {str(e)[:120]}]")
        print(f"    [Falling back to Python-loop approach]")
        del traced
        return _bench_nki_mh_pyloop(
            num_heads, seqlen, d_head, Q_bf16, K_bf16, V_bf16, warmup, iters
        )

    # Warmup
    for _ in range(warmup):
        _ = traced(q_t, k_t, v)

    # Benchmark
    times = []
    for _ in range(iters):
        t0 = time.time()
        _ = traced(q_t, k_t, v)
        t1 = time.time()
        times.append((t1 - t0) * 1e6)

    lat_us = sum(times) / len(times)

    # Non-causal attention FLOPS: 4 * heads * seq^2 * d
    flops = 4.0 * num_heads * seqlen * seqlen * d_head
    tflops = flops / (lat_us * 1e-6) / 1e12

    # Reference for correctness (head 0)
    scale = 1.0 / math.sqrt(d_head)
    q_f = Q_bf16[0].float().unsqueeze(0)
    k_f = K_bf16[0].float().unsqueeze(0)
    v_f = V_bf16[0].float().unsqueeze(0)
    s = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    p = torch.softmax(s, dim=-1)
    o_ref = torch.matmul(p, v_f).squeeze(0)

    o_nki = output[0].float()  # head 0 output
    cos_sim = torch.nn.functional.cosine_similarity(
        o_ref.flatten().unsqueeze(0),
        o_nki.flatten().unsqueeze(0),
    ).item()

    del traced
    return lat_us, tflops, compile_s, cos_sim


def _bench_nki_mh_pyloop(
    num_heads, seqlen, d_head, Q_bf16, K_bf16, V_bf16, warmup=3, iters=10
):
    """Fallback: benchmark NKI single-head kernel via Python loop over heads."""
    from backends.NEURON.nki_kernels.flash_attention import nki_flash_attn_bf16_pipe_opt

    q_t_0 = Q_bf16[0].t().contiguous()
    k_t_0 = K_bf16[0].t().contiguous()
    v_0 = V_bf16[0].contiguous()

    try:
        t0 = time.time()
        traced = torch_neuronx.trace(
            nki_flash_attn_bf16_pipe_opt,
            (q_t_0, k_t_0, v_0),
            compiler_args=["--auto-cast", "none"],
        )
        compile_s = time.time() - t0
    except Exception as e:
        return None, None, str(e)[:200], None

    try:
        output_0 = traced(q_t_0, k_t_0, v_0)
    except Exception as e:
        return None, None, f"runtime: {str(e)[:200]}", None

    q_ts = [Q_bf16[h].t().contiguous() for h in range(num_heads)]
    k_ts = [K_bf16[h].t().contiguous() for h in range(num_heads)]
    vs = [V_bf16[h].contiguous() for h in range(num_heads)]

    for _ in range(warmup):
        for h in range(num_heads):
            _ = traced(q_ts[h], k_ts[h], vs[h])

    times = []
    for _ in range(iters):
        t0 = time.time()
        for h in range(num_heads):
            _ = traced(q_ts[h], k_ts[h], vs[h])
        t1 = time.time()
        times.append((t1 - t0) * 1e6)

    lat_us = sum(times) / len(times)
    flops = 4.0 * num_heads * seqlen * seqlen * d_head
    tflops = flops / (lat_us * 1e-6) / 1e12

    scale = 1.0 / math.sqrt(d_head)
    q_f = Q_bf16[0].float().unsqueeze(0)
    k_f = K_bf16[0].float().unsqueeze(0)
    v_f = V_bf16[0].float().unsqueeze(0)
    s = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    p = torch.softmax(s, dim=-1)
    o_ref = torch.matmul(p, v_f).squeeze(0)

    o_nki = output_0.float()
    cos_sim = torch.nn.functional.cosine_similarity(
        o_ref.flatten().unsqueeze(0),
        o_nki.flatten().unsqueeze(0),
    ).item()

    del traced
    return lat_us, tflops, compile_s, cos_sim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    D_HEAD = 128

    if args.quick:
        configs = [
            # (num_heads, seqlen)
            (8, 512),
            (8, 1024),
            (8, 2048),
        ]
    else:
        configs = [
            (8, 128),
            (8, 256),
            (8, 512),
            (8, 1024),
            (8, 2048),
            (8, 4096),
            (4, 512),
            (4, 1024),
            (4, 2048),
            (4, 4096),
            (16, 512),
            (16, 1024),
            (16, 2048),
        ]

    print("=" * 110)
    print("  NKI Multi-Head Flash Attention vs Compiled SDPA (single NeuronCore)")
    print("=" * 110)
    print(f"  d_head={D_HEAD}, configs={len(configs)}")
    print(f"  Both: non-causal, bf16, --auto-cast none")
    print()

    results = []

    for num_heads, seqlen in configs:
        print(f"--- heads={num_heads} seqlen={seqlen} d={D_HEAD} ---")

        # SDPA
        sdpa_result = bench_sdpa(num_heads, seqlen, D_HEAD)
        if len(sdpa_result) == 4:
            sdpa_lat, sdpa_tflops, sdpa_compile, sdpa_cos = sdpa_result
        else:
            sdpa_lat, sdpa_tflops, sdpa_err = sdpa_result
            sdpa_cos = None
            sdpa_compile = sdpa_err

        if sdpa_lat is not None:
            print(
                f"  SDPA:     {sdpa_tflops:6.2f} TFLOPS  "
                f"lat={sdpa_lat:8.0f}us  cos={sdpa_cos:.6f}  "
                f"compile={sdpa_compile:.1f}s"
            )
        else:
            print(f"  SDPA:     FAILED  {sdpa_compile}")

        # NKI
        nki_lat, nki_tflops, nki_compile, nki_cos = bench_nki_mh(
            num_heads, seqlen, D_HEAD
        )

        if nki_lat is not None:
            print(
                f"  NKI-MH:   {nki_tflops:6.2f} TFLOPS  "
                f"lat={nki_lat:8.0f}us  cos={nki_cos:.6f}  "
                f"compile={nki_compile:.1f}s"
            )
        else:
            print(f"  NKI-MH:   FAILED  {nki_compile}")

        # Speedup
        if sdpa_lat is not None and nki_lat is not None:
            speedup = nki_tflops / sdpa_tflops if sdpa_tflops > 0 else 0
            print(f"  Speedup:  {speedup:.2f}x (NKI / SDPA)")

        results.append(
            {
                "num_heads": num_heads,
                "seqlen": seqlen,
                "sdpa_tflops": sdpa_tflops,
                "sdpa_lat": sdpa_lat,
                "sdpa_cos": sdpa_cos,
                "nki_tflops": nki_tflops,
                "nki_lat": nki_lat,
                "nki_cos": nki_cos,
            }
        )
        print()

    # Summary table
    print("=" * 110)
    print("  SUMMARY")
    print("=" * 110)
    print(
        f"  {'Heads':>5s} {'SeqLen':>6s} | "
        f"{'SDPA TFLOPS':>11s} {'lat(us)':>8s} {'cos':>8s} | "
        f"{'NKI TFLOPS':>10s} {'lat(us)':>8s} {'cos':>8s} | "
        f"{'Speedup':>7s}"
    )
    print("-" * 110)
    for r in results:
        sdpa_t = f"{r['sdpa_tflops']:6.2f}" if r["sdpa_tflops"] else "  FAIL"
        sdpa_l = f"{r['sdpa_lat']:8.0f}" if r["sdpa_lat"] else "     N/A"
        sdpa_c = f"{r['sdpa_cos']:.6f}" if r["sdpa_cos"] else "     N/A"
        nki_t = f"{r['nki_tflops']:6.2f}" if r["nki_tflops"] else "  FAIL"
        nki_l = f"{r['nki_lat']:8.0f}" if r["nki_lat"] else "     N/A"
        nki_c = f"{r['nki_cos']:.6f}" if r["nki_cos"] else "     N/A"
        if r["sdpa_tflops"] and r["nki_tflops"]:
            sp = f"{r['nki_tflops'] / r['sdpa_tflops']:.2f}x"
        else:
            sp = "   N/A"
        print(
            f"  {r['num_heads']:5d} {r['seqlen']:6d} | "
            f"{sdpa_t:>11s} {sdpa_l:>8s} {sdpa_c:>8s} | "
            f"{nki_t:>10s} {nki_l:>8s} {nki_c:>8s} | "
            f"{sp:>7s}"
        )


if __name__ == "__main__":
    main()
