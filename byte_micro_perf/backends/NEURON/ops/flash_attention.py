import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[3]))

from core.ops.llm_ops import FlashAttentionOp

# Flash Attention on Neuron
#
# SDPA (torch.nn.functional.scaled_dot_product_attention) works on Neuron
# and dispatches to the built-in flash_fwd kernel. Benchmarked via
# bench_flash_attention.py using torch_neuronx.trace().
#
# Results (trn2.3xlarge, SDK 2.28, bf16):
#   Prefill peak: 5.94 TFLOPS at (8,1,128) seq_len=18432
#   Prefill max compilable seq_len: 10240 (64 Q heads), 20480+ (8 Q heads)
#   Decode: memory-bandwidth-bound (<0.05 TFLOPS), latency scales with batch*cache*heads
#
# Limitations:
#   - torch_neuronx.trace() required (one compilation per unique shape)
#   - Compiler OOM / instruction limit at seq_len >= 12288 with 64 Q heads
#   - GQA requires repeat_interleave expansion of K/V heads
#   - Not representative of production Neuron inference (NxD Inference uses
#     chunked/paged attention with dynamic shapes)
#
# The SDPA provider is NOT added to OP_MAPPING because the framework's
# FlashAttentionOp expects a _run_func that operates on pre-allocated tensors
# in eager/lazy mode, while Neuron requires torch_neuronx.trace() compilation.
# See bench_flash_attention.py for the standalone benchmark approach.
#
# Future: An NKI attention provider (attention_cte/attention_tkg from nki-library)
# could be integrated using the same torch_neuronx.trace() pattern, but would
# face the same NKI caching limitation (cache_key=0) discovered in Task 009.
OP_MAPPING = {}
