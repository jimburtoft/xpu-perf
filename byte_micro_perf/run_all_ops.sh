#!/bin/bash
# Run each compute op individually to isolate OOM crashes.
# Results are written per-op so a crash only loses that one op.
# Do NOT use set -e: we want to continue after individual op failures

VENV="/opt/aws_neuronx_venv_pytorch_inference_vllm_0_13/bin/activate"
WORKDIR="/home/ubuntu/xpu_perf/byte_micro_perf"
LOGDIR="/home/ubuntu/op_logs"
DEVICE=0

# All compute ops (25 total, no sort -- no core class exists)
OPS=(
    add sub mul cast div sin cos exp log sqrt
    reduce_max reduce_min reduce_sum topk
    layer_norm rms_norm softmax
    gelu silu embedding
    gather index_add index_select scatter
    gemm
)

mkdir -p "$LOGDIR"

source "$VENV"
cd "$WORKDIR"

# Clean stale compile cache locks
find /var/tmp/neuron-compile-cache/ -name '*.lock' -delete 2>/dev/null || true

PASSED=0
FAILED=0
SKIPPED=0

for op in "${OPS[@]}"; do
    logfile="$LOGDIR/${op}.log"
    echo "=== Running op: $op ==="

    # Check if results already exist
    if [ -d "$WORKDIR/reports/NEURON/NeuronCore-v3/$op" ]; then
        echo "  -> Results already exist, skipping."
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Run with timeout (20 min per op, gemm gets 60 min)
    timeout_val=1200
    if [ "$op" = "gemm" ]; then
        timeout_val=3600
    fi

    timeout "$timeout_val" python launch.py \
        --backend NEURON \
        --task "$op" \
        --device "$DEVICE" \
        > "$logfile" 2>&1
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        echo "  -> PASSED"
        PASSED=$((PASSED + 1))
    elif [ $exit_code -eq 124 ]; then
        echo "  -> TIMEOUT (${timeout_val}s)"
        FAILED=$((FAILED + 1))
    else
        echo "  -> FAILED (exit code $exit_code)"
        FAILED=$((FAILED + 1))
    fi

    # Clean stale locks between ops
    find /var/tmp/neuron-compile-cache/ -name '*.lock' -delete 2>/dev/null || true

    echo ""
done

echo "==============================="
echo "SUMMARY: $PASSED passed, $FAILED failed, $SKIPPED skipped (of ${#OPS[@]} total)"
echo "==============================="
echo "Results in: $WORKDIR/reports/NEURON/NeuronCore-v3/"
echo "Logs in: $LOGDIR/"
