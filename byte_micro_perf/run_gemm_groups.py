#!/usr/bin/env python3
"""Run GEMM benchmark cases with per-group subprocess isolation.

The standard launch.py dispatches all 636 GEMM cases in a single subprocess.
XLA compilation caches accumulate across unique shapes, eventually OOMing the
24 GB NeuronCore (LNC=2). After the first OOM, XLA device state is corrupted
and all remaining cases fail.

This script splits GEMM cases into groups of (dtype, K, N) and runs each group
in a separate launch.py process. Each process handles 52 M values for one
(dtype, K, N) combination. If a group OOMs, only that group's results are lost.

Key design decisions:
- Uses os.setsid() + os.killpg() to kill the ENTIRE process tree on timeout.
  Without this, mp.spawn grandchild workers survive and hold NeuronCores.
- Verifies NeuronCores are free before each group via neuron-ls.
- Flushes stdout after each print for real-time log visibility.

Usage:
    source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate
    cd /home/ubuntu/xpu_perf/byte_micro_perf
    python -u run_gemm_groups.py --device 0

Results are merged into the standard report location:
    reports/NEURON/NeuronCore-v3/gemm/torch/gemm-torch.{csv,jsonl}
"""

import argparse
import json
import os
import pathlib
import signal
import shutil
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = pathlib.Path(__file__).parent.absolute()

# Neuron-supported GEMM dtypes (matches backends/NEURON/ops/gemm.py)
SUPPORTED_DTYPES = ["float32", "float16", "bfloat16"]

# The K,N combos from the standard workload
KN_COMBOS = [
    [4096, 4096],
    [8192, 8192],
    [8192, 1024],
    [1024, 8192],
]

# M values from the standard workload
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


def log(msg):
    """Print with flush for real-time log visibility."""
    print(msg, flush=True)


def kill_process_tree(pgid):
    """Kill entire process group (parent + all children/grandchildren)."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        pass


def wait_for_cores_free(max_wait=30):
    """Wait until no user processes hold NeuronCores.

    Returns True if cores are free, False if timed out.
    """
    for _ in range(max_wait):
        result = subprocess.run(
            ["neuron-ls"],
            capture_output=True,
            text=True,
        )
        # neuron-ls output has a PID column; if no PID is shown, cores are free.
        # When a process holds cores, there's a numeric PID in the output.
        # Parse: look for rows with a PID (digit sequence in PID column position)
        lines = result.stdout.strip().split("\n")
        has_pid = False
        for line in lines:
            # Table rows with data have '|' separators
            if "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            # PID is typically the 6th column (index 5) in the table
            if len(parts) > 6:
                pid_field = parts[
                    6
                ]  # 0-indexed after split: empty, DEVICE, CORES, CORE_IDS, MEMORY, PCI, PID, ...
                if pid_field.isdigit():
                    has_pid = True
                    break
        if not has_pid:
            return True
        time.sleep(1)
    return False


def clean_stale_locks():
    """Remove stale compile cache lock files."""
    os.system("find /var/tmp/neuron-compile-cache/ -name '*.lock' -delete 2>/dev/null")


def make_group_workload(dtype, K, N, M_values, workdir):
    """Create a temporary workload JSON for a single (dtype, K, N) group."""
    workload = {
        "cases": [
            {
                "arg_type": "default",
                "dtype": [dtype],
                "K.N": [[K, N]],
                "M": M_values,
            }
        ]
    }
    task_dir = workdir / "tensor_gemm_ops"
    task_dir.mkdir(parents=True, exist_ok=True)
    json_path = task_dir / "gemm.json"
    with open(json_path, "w") as f:
        json.dump(workload, f, indent=2)
    return workdir


def run_group(dtype, K, N, M_values, device, report_base, timeout=1800):
    """Run one (dtype, K, N) GEMM group in a subprocess.

    Uses process groups to ensure ALL child processes (including mp.spawn
    grandchildren) are killed on timeout or failure.
    """
    group_name = f"gemm_{dtype}_K{K}_N{N}"
    log(f"\n{'=' * 60}")
    log(f"Running group: {group_name} ({len(M_values)} M values)")
    log(f"{'=' * 60}")

    # Verify NeuronCores are free before starting
    if not wait_for_cores_free(max_wait=30):
        log(f"  -> SKIPPED (NeuronCores still held by another process after 30s)")
        # Force kill any python processes holding cores
        os.system("pkill -9 -f 'multiprocessing.spawn' 2>/dev/null")
        time.sleep(3)
        if not wait_for_cores_free(max_wait=10):
            log(f"  -> FATAL: Cannot free NeuronCores, skipping group")
            return []

    clean_stale_locks()

    # Create temp workload dir
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix=f"gemm_{dtype}_{K}_{N}_"))
    proc = None
    try:
        task_dir = make_group_workload(dtype, K, N, M_values, tmpdir)
        group_report_dir = tmpdir / "reports"

        cmd = [
            sys.executable,
            "launch.py",
            "--backend",
            "NEURON",
            "--task",
            "gemm",
            "--task_dir",
            str(task_dir),
            "--device",
            str(device),
            "--report_dir",
            str(group_report_dir),
        ]

        # Start in new process group so we can kill the entire tree
        proc = subprocess.Popen(
            cmd,
            cwd=str(SCRIPT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=os.setsid,
        )

        start_time = time.time()
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            log(f"  -> TIMEOUT ({elapsed:.0f}s / {timeout}s limit)")
            # Kill entire process group
            kill_process_tree(proc.pid)
            proc.wait()
            time.sleep(2)
            return []

        elapsed = time.time() - start_time

        if proc.returncode == 0:
            log(f"  -> PASSED ({elapsed:.0f}s)")
        else:
            log(f"  -> FAILED (exit code {proc.returncode}, {elapsed:.0f}s)")
            stderr_lines = stderr.strip().split("\n")
            for line in stderr_lines[-5:]:
                if line.strip():
                    log(f"     {line}")

        # Collect results from the group's report directory
        results = collect_group_results(group_report_dir, group_name)
        return results

    except Exception as e:
        log(f"  -> ERROR: {e}")
        if proc is not None:
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        return []
    finally:
        # Ensure process is dead before cleanup
        if proc is not None and proc.poll() is None:
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        # Give NeuronCores time to release
        time.sleep(2)

        # Clean up temp dir
        shutil.rmtree(tmpdir, ignore_errors=True)


def collect_group_results(report_dir, group_name):
    """Collect JSONL results from a group's report directory."""
    results = []
    jsonl_path = (
        report_dir / "NEURON" / "NeuronCore-v3" / "gemm" / "torch" / "gemm-torch.jsonl"
    )
    if jsonl_path.exists():
        import jsonlines

        with jsonlines.open(jsonl_path) as reader:
            for item in reader:
                results.append(item)
        log(f"  -> Collected {len(results)} results")
    else:
        # Try to find any results via CSV
        csv_path = (
            report_dir
            / "NEURON"
            / "NeuronCore-v3"
            / "gemm"
            / "torch"
            / "gemm-torch.csv"
        )
        if csv_path.exists():
            import csv

            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    results.append(
                        {
                            "sku_name": row.get("sku_name", "NeuronCore-v3"),
                            "op_name": "gemm",
                            "provider": "torch",
                            "arguments": {
                                k: v
                                for k, v in row.items()
                                if k
                                not in (
                                    "sku_name",
                                    "op_name",
                                    "provider",
                                    "latency(us)",
                                    "read_bytes(B)",
                                    "write_bytes(B)",
                                    "io_bytes(B)",
                                    "mem_bw(GB/s)",
                                    "calc_flops",
                                    "calc_flops_power(tflops)",
                                    "calc_mem_ratio",
                                    "kernels",
                                )
                            },
                            "targets": {
                                k: v
                                for k, v in row.items()
                                if k
                                in (
                                    "latency(us)",
                                    "read_bytes(B)",
                                    "write_bytes(B)",
                                    "io_bytes(B)",
                                    "mem_bw(GB/s)",
                                    "calc_flops",
                                    "calc_flops_power(tflops)",
                                    "calc_mem_ratio",
                                    "kernels",
                                )
                            },
                        }
                    )
            log(f"  -> Collected {len(results)} results (from CSV)")
        else:
            # Debug: list what's actually in the report dir
            log(f"  -> No results found")
            if report_dir.exists():
                for p in sorted(report_dir.rglob("*")):
                    if p.is_file():
                        log(f"     found: {p.relative_to(report_dir)}")
    return results


def write_merged_reports(all_results, report_base):
    """Write merged GEMM results in the standard framework format."""
    if not all_results:
        log("\nNo results to write.")
        return

    target_dir = report_base / "NEURON" / "NeuronCore-v3" / "gemm" / "torch"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Write JSONL
    jsonl_path = target_dir / "gemm-torch.jsonl"
    try:
        import jsonlines

        with jsonlines.open(jsonl_path, "w") as writer:
            writer.write_all(all_results)
    except ImportError:
        with open(jsonl_path, "w") as f:
            for item in all_results:
                f.write(json.dumps(item) + "\n")

    # Write CSV
    csv_path = target_dir / "gemm-torch.csv"
    if all_results:
        import csv

        first = all_results[0]
        keys = ["sku_name", "op_name", "provider"]
        keys.extend(first["arguments"].keys())
        keys.extend(first["targets"].keys())

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for item in all_results:
                row = {
                    "sku_name": item["sku_name"],
                    "op_name": item["op_name"],
                    "provider": item["provider"],
                }
                row.update(item["arguments"])
                row.update(item["targets"])
                writer.writerow(row)

    log(f"\nMerged {len(all_results)} results written to:")
    log(f"  JSONL: {jsonl_path}")
    log(f"  CSV:   {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run GEMM benchmarks with subprocess isolation"
    )
    parser.add_argument("--device", type=int, default=0, help="NeuronCore device index")
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Timeout per group in seconds (default: 1800 = 30 min)",
    )
    parser.add_argument(
        "--report_dir",
        type=str,
        default=str(SCRIPT_DIR / "reports"),
        help="Base report directory",
    )
    args = parser.parse_args()

    report_base = pathlib.Path(args.report_dir)

    log(f"GEMM Group Benchmark")
    log(f"  Device: {args.device}")
    log(f"  Timeout per group: {args.timeout}s")
    log(f"  Report dir: {report_base}")
    log(f"  Dtypes: {SUPPORTED_DTYPES}")
    log(f"  K,N combos: {KN_COMBOS}")
    log(f"  M values: {len(M_VALUES)} ({M_VALUES[0]} to {M_VALUES[-1]})")

    clean_stale_locks()

    all_results = []
    total_groups = len(SUPPORTED_DTYPES) * len(KN_COMBOS)
    passed = 0
    failed = 0
    group_idx = 0

    for dtype in SUPPORTED_DTYPES:
        for kn in KN_COMBOS:
            K, N = kn
            group_idx += 1
            log(f"\n[{group_idx}/{total_groups}]")

            results = run_group(
                dtype, K, N, M_VALUES, args.device, report_base, timeout=args.timeout
            )
            if results:
                all_results.extend(results)
                passed += 1
            else:
                failed += 1

            clean_stale_locks()

    # Write merged results
    write_merged_reports(all_results, report_base)

    log(f"\n{'=' * 60}")
    log(f"GEMM BENCHMARK SUMMARY")
    log(f"{'=' * 60}")
    log(f"Groups: {passed} passed, {failed} failed (of {total_groups} total)")
    log(f"Total results: {len(all_results)}")
    log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
