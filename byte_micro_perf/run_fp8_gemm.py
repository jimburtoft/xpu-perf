#!/usr/bin/env python3
"""Standalone FP8 GEMM benchmark for xpu-perf Neuron backend.

Tests FP8 E4M3 and E5M2 NKI GEMM kernels with double_row performance mode
on NeuronCore-v3 (trn2). Compares three kernel variants:
  1. nki_fp8       -- FP8 nc_matmul with double_row (2x throughput target)
  2. nki_fp8_no_dr -- FP8 nc_matmul without double_row (control)
  3. nki           -- BF16 nc_matmul (baseline from Task 009)

Runs each case as a separate torch_neuronx.trace() call with subprocess
isolation to avoid XLA state corruption from OOM or compilation failures.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    export NEURON_RT_VISIBLE_CORES=0
    cd /home/ubuntu/xpu_perf/byte_micro_perf
    python -u run_fp8_gemm.py [--quick] [--device 0]

Results written to:
    reports/NEURON/NeuronCore-v3/gemm/nki_fp8/gemm-nki_fp8.csv
    reports/NEURON/NeuronCore-v3/gemm/nki_fp8/gemm-nki_fp8.jsonl
"""

import argparse
import csv
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = pathlib.Path(__file__).parent.absolute()

# FP8 dtype -- use E5M2 only (E4M3FN blocked at HLO, same compute path)
FP8_DTYPES = ["fp8_e5m2"]

# Kernel variants to benchmark
KERNEL_VARIANTS = [
    "nki_fp8",
    "nki_fp8_dr_ap",
    "nki_fp8_dr_dma_ap",
    "nki_fp8_no_dr",
    "nki",
]

# K,N combos matching Task 009 baseline
KN_COMBOS = [
    [4096, 4096],
    [8192, 8192],
    [8192, 1024],
    [1024, 8192],
]

# M values -- same as standard workload
M_VALUES = [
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

# Quick mode subset
QUICK_M_VALUES = [1, 4, 16, 64, 128, 512, 1024, 4096]
QUICK_KN_COMBOS = [[4096, 4096], [8192, 1024]]


def log(msg):
    print(msg, flush=True)


# ---- Single-case benchmark worker (runs in subprocess) ----

WORKER_SCRIPT = '''
"""Worker: benchmark one (variant, dtype, M, K, N) case."""
import sys
import os
import time
import json
import torch

# NKI compiler needs this for trn2 target
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import torch_neuronx

# Suppress torch_neuronx compile logs
import logging
logging.getLogger("Neuron").setLevel(logging.WARNING)

variant = sys.argv[1]   # nki_fp8, nki_fp8_no_dr, nki
dtype_str = sys.argv[2]  # fp8_e4m3, fp8_e5m2, bfloat16
M = int(sys.argv[3])
K = int(sys.argv[4])
N = int(sys.argv[5])

# Map dtype string to torch dtype
DTYPE_MAP = {
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
torch_dtype = DTYPE_MAP[dtype_str]
is_fp8 = dtype_str.startswith("fp8")

# Create test tensors -- BF16 then cast for FP8
a_t_bf16 = torch.randn(K, M, dtype=torch.bfloat16)
b_bf16 = torch.randn(K, N, dtype=torch.bfloat16)

if is_fp8:
    a_t_input = a_t_bf16.to(torch_dtype)
    b_input = b_bf16.to(torch_dtype)
else:
    a_t_input = a_t_bf16 if dtype_str == "bfloat16" else a_t_bf16.to(torch_dtype)
    b_input = b_bf16 if dtype_str == "bfloat16" else b_bf16.to(torch_dtype)

# Import the right kernel
sys.path.insert(0, ".")
if variant == "nki_fp8":
    from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_kernel as kernel_fn
elif variant == "nki_fp8_no_dr":
    from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_no_double_row_kernel as kernel_fn
elif variant == "nki_fp8_dr_ap":
    from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_dr_ap_kernel as kernel_fn
elif variant == "nki_fp8_dr_dma_ap":
    from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_dr_dma_ap_kernel as kernel_fn
elif variant == "nki":
    from backends.NEURON.nki_kernels.matmul import nki_matmul_kernel as kernel_fn
else:
    raise ValueError(f"Unknown variant: {variant}")

# Trace the kernel
try:
    t_compile_start = time.time()
    traced = torch_neuronx.trace(
        kernel_fn,
        (a_t_input, b_input),
        compiler_args=["--auto-cast", "none"],
    )
    t_compile = time.time() - t_compile_start
except Exception as e:
    result = {
        "status": "compile_error",
        "error": str(e),
        "variant": variant,
        "dtype": dtype_str,
        "M": M, "K": K, "N": N,
    }
    print("RESULT:" + json.dumps(result))
    sys.exit(0)

# Warmup (3 runs)
for _ in range(3):
    _ = traced(a_t_input, b_input)

# Benchmark (10 timed runs)
NUM_RUNS = 10
times = []
for _ in range(NUM_RUNS):
    t0 = time.time()
    _ = traced(a_t_input, b_input)
    t1 = time.time()
    times.append((t1 - t0) * 1e6)  # microseconds

# Correctness: compare against BF16 torch.matmul
a_bf16 = a_t_bf16.t().contiguous()  # [M, K]
c_ref = torch.matmul(a_bf16, b_bf16.to(torch.bfloat16))  # [M, N]
c_nki = traced(a_t_input, b_input).to(torch.float32)
c_ref_f32 = c_ref.to(torch.float32)

cos_sim = torch.nn.functional.cosine_similarity(
    c_ref_f32.flatten().unsqueeze(0),
    c_nki.flatten().unsqueeze(0),
).item()
max_abs_err = (c_ref_f32 - c_nki).abs().max().item()

# Compute metrics
latency_us = sum(times) / len(times)
flops = 2.0 * M * K * N
tflops = flops / (latency_us * 1e-6) / 1e12

# Input sizes
if is_fp8:
    read_bytes = M * K * 1 + K * N * 1  # 1 byte per FP8 element
else:
    read_bytes = M * K * 2 + K * N * 2  # 2 bytes per BF16 element
write_bytes = M * N * 2  # BF16 output always
io_bytes = read_bytes + write_bytes
mem_bw_gbs = io_bytes / (latency_us * 1e-6) / 1e9

result = {
    "status": "ok",
    "variant": variant,
    "dtype": dtype_str,
    "M": M, "K": K, "N": N,
    "latency_us": latency_us,
    "tflops": tflops,
    "cos_sim": cos_sim,
    "max_abs_err": max_abs_err,
    "compile_time_s": t_compile,
    "read_bytes": read_bytes,
    "write_bytes": write_bytes,
    "io_bytes": io_bytes,
    "mem_bw_gbs": mem_bw_gbs,
    "calc_flops": flops,
    "times_us": times,
}
print("RESULT:" + json.dumps(result))
'''


def kill_process_tree(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def wait_for_cores_free(max_wait=30):
    for _ in range(max_wait):
        result = subprocess.run(["neuron-ls"], capture_output=True, text=True)
        lines = result.stdout.strip().split("\n")
        has_pid = False
        for line in lines:
            if "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) > 6 and parts[6].isdigit():
                has_pid = True
                break
        if not has_pid:
            return True
        time.sleep(1)
    return False


def run_single_case(variant, dtype, M, K, N, timeout=600):
    """Run one benchmark case in a subprocess."""
    # Write worker script to temp file
    worker_fd, worker_path = tempfile.mkstemp(suffix=".py", prefix="fp8_worker_")
    try:
        with os.fdopen(worker_fd, "w") as f:
            f.write(WORKER_SCRIPT)

        cmd = [
            sys.executable,
            worker_path,
            variant,
            dtype,
            str(M),
            str(K),
            str(N),
        ]

        proc = subprocess.Popen(
            cmd,
            cwd=str(SCRIPT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )

        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            proc.wait()
            return {
                "status": "timeout",
                "variant": variant,
                "dtype": dtype,
                "M": M,
                "K": K,
                "N": N,
            }

        # Parse result from stdout
        for line in stdout.strip().split("\n"):
            if line.startswith("RESULT:"):
                return json.loads(line[7:])

        return {
            "status": "no_result",
            "variant": variant,
            "dtype": dtype,
            "M": M,
            "K": K,
            "N": N,
            "stderr": stderr[-500:] if stderr else "",
        }
    finally:
        os.unlink(worker_path)


def write_results(all_results, report_base):
    """Write results to CSV and JSONL."""
    if not all_results:
        log("No results to write.")
        return

    target_dir = report_base / "NEURON" / "NeuronCore-v3" / "gemm" / "nki_fp8"
    target_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = target_dir / "gemm-nki_fp8.csv"
    fields = [
        "variant",
        "dtype",
        "M",
        "K",
        "N",
        "latency_us",
        "tflops",
        "cos_sim",
        "max_abs_err",
        "compile_time_s",
        "read_bytes",
        "write_bytes",
        "io_bytes",
        "mem_bw_gbs",
        "calc_flops",
        "status",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)

    # JSONL
    jsonl_path = target_dir / "gemm-nki_fp8.jsonl"
    with open(jsonl_path, "w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")

    log(f"\nResults written to:")
    log(f"  CSV:   {csv_path}")
    log(f"  JSONL: {jsonl_path}")


def main():
    parser = argparse.ArgumentParser(description="FP8 GEMM Benchmark")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--timeout", type=int, default=600, help="Timeout per case in seconds"
    )
    parser.add_argument("--report_dir", type=str, default=str(SCRIPT_DIR / "reports"))
    parser.add_argument(
        "--quick", action="store_true", help="Run quick subset of shapes"
    )
    parser.add_argument(
        "--fp8-only", action="store_true", help="Skip BF16 baseline (nki variant)"
    )
    parser.add_argument(
        "--double-row-only",
        action="store_true",
        help="Only test nki_fp8 (skip no_dr and nki)",
    )
    args = parser.parse_args()

    os.environ["NEURON_RT_VISIBLE_CORES"] = str(args.device)

    report_base = pathlib.Path(args.report_dir)
    m_values = QUICK_M_VALUES if args.quick else M_VALUES
    kn_combos = QUICK_KN_COMBOS if args.quick else KN_COMBOS

    # Determine which variants to run
    variants_dtypes = []
    for fp8_dtype in FP8_DTYPES:
        variants_dtypes.append(("nki_fp8", fp8_dtype))
        variants_dtypes.append(("nki_fp8_dr_ap", fp8_dtype))
        variants_dtypes.append(("nki_fp8_dr_dma_ap", fp8_dtype))
        if not args.double_row_only:
            variants_dtypes.append(("nki_fp8_no_dr", fp8_dtype))
    if not args.fp8_only and not args.double_row_only:
        variants_dtypes.append(("nki", "bfloat16"))

    total_cases = len(variants_dtypes) * len(kn_combos) * len(m_values)

    log(f"FP8 GEMM Benchmark")
    log(f"  Device: {args.device}")
    log(f"  Variants x dtypes: {len(variants_dtypes)}")
    log(f"  K,N combos: {len(kn_combos)}")
    log(f"  M values: {len(m_values)} ({m_values[0]} to {m_values[-1]})")
    log(f"  Total cases: {total_cases}")
    log(f"  Timeout per case: {args.timeout}s")

    all_results = []
    case_idx = 0
    ok_count = 0
    fail_count = 0

    for variant, dtype in variants_dtypes:
        for K, N in kn_combos:
            # Check cores free before each (K, N) group
            if not wait_for_cores_free(max_wait=15):
                log("WARNING: NeuronCores not free, attempting cleanup...")
                os.system("pkill -9 -f 'fp8_worker' 2>/dev/null")
                time.sleep(3)

            for M in m_values:
                case_idx += 1
                label = f"[{case_idx}/{total_cases}] {variant} {dtype} M={M:>5d} K={K} N={N}"

                result = run_single_case(variant, dtype, M, K, N, timeout=args.timeout)

                if result.get("status") == "ok":
                    ok_count += 1
                    tflops = result.get("tflops", 0)
                    cos = result.get("cos_sim", 0)
                    lat = result.get("latency_us", 0)
                    log(
                        f"  OK   {label}  {tflops:.1f} TFLOPS  cos={cos:.6f}  {lat:.0f}us"
                    )
                else:
                    fail_count += 1
                    status = result.get("status", "unknown")
                    err = result.get("error", result.get("stderr", ""))[:100]
                    log(f"  FAIL {label}  [{status}] {err}")

                all_results.append(result)

                # Brief pause between cases for core cleanup
                time.sleep(0.5)

    write_results(all_results, report_base)

    log(f"\n{'=' * 60}")
    log(f"FP8 GEMM BENCHMARK SUMMARY")
    log(f"{'=' * 60}")
    log(f"  OK: {ok_count}  FAIL: {fail_count}  Total: {case_idx}")
    log(f"{'=' * 60}")

    # Print summary table by variant/dtype
    log(f"\nPeak TFLOPS by variant:")
    for variant, dtype in variants_dtypes:
        subset = [
            r
            for r in all_results
            if r.get("variant") == variant
            and r.get("dtype") == dtype
            and r.get("status") == "ok"
        ]
        if subset:
            peak = max(r["tflops"] for r in subset)
            mean = sum(r["tflops"] for r in subset) / len(subset)
            log(
                f"  {variant:20s} {dtype:12s}  peak={peak:.1f}  mean={mean:.1f}  n={len(subset)}"
            )
        else:
            log(f"  {variant:20s} {dtype:12s}  no results")


if __name__ == "__main__":
    main()
