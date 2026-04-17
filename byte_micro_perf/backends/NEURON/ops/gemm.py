import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).absolute().parents[3]))

import torch
from core.ops.tensor_gemm_ops import GemmOp
from core.utils import OpTensorInfo

OP_MAPPING = {}


class NeuronGemmOp(GemmOp):
    # Neuron unsupported dtypes for GEMM:
    # - tfloat32: CUDA-specific TensorFloat-32 format, no Neuron equivalent
    # - int8: Neuron does not support CUDA-style int8 GEMM
    # - float64: Neuron hardware does not support FP64
    UNSUPPORTED_DTYPES = {"tfloat32", "int8", "float64"}

    def __init__(self, args_dict, backend, *args, **kwargs):
        if args_dict.get("dtype") in self.UNSUPPORTED_DTYPES:
            raise NotImplementedError(
                f"Neuron does not support {args_dict['dtype']} GEMM"
            )
        super().__init__(args_dict, backend, *args, **kwargs)


class NkiGemmOp(GemmOp):
    """GEMM using an NKI kernel instead of torch.matmul.

    The NKI kernel (nki_matmul_kernel) accepts A^T [K, M] as the
    stationary operand. We pre-allocate this transposed tensor as
    an additional input so the transpose is not in the timed path.
    """

    UNSUPPORTED_DTYPES = {"tfloat32", "int8", "float64"}

    def __init__(self, args_dict, backend, *args, **kwargs):
        if args_dict.get("dtype") in self.UNSUPPORTED_DTYPES:
            raise NotImplementedError(
                f"Neuron does not support {args_dict['dtype']} GEMM"
            )
        super().__init__(args_dict, backend, *args, **kwargs)

    def prepare(self):
        # Call parent prepare to set up M, K, N, dtypes, flops, etc.
        super().prepare()

        # Add a_t [K, M] as an additional input tensor for the NKI kernel.
        # This is allocated once per benchmark case; the data is random.
        self.input_tensor_info["a_t"] = OpTensorInfo(
            shape=[self.K, self.M],
            dtype=self.torch_dtype,
            device=self.backend.get_torch_device_name(),
        )

        # Override the run function to use the NKI kernel
        self._run_func = self.nki_gemm_run

    def nki_gemm_run(self, tensor_mapping):
        from backends.NEURON.nki_kernels.matmul import nki_matmul_kernel

        a_t = tensor_mapping["a_t"]  # [K, M]
        b = tensor_mapping["b"]  # [K, N]

        # Kernel returns output allocated in HBM (writing to input params
        # is not visible to XLA).
        c = nki_matmul_kernel(a_t, b)
        return c


class NkiFp8GemmOp(GemmOp):
    """FP8 GEMM using NKI kernel with double_row performance mode.

    Uses nki_matmul_fp8_kernel which provides 2x matmul throughput on
    NeuronCore-v3 (trn2) by packing two FP8 element pairs per cycle.
    Both inputs are FP8 (E4M3 or E5M2), output is BF16.

    FP8 tensors are created by generating random BF16 data and casting
    to FP8 (torch.randn does not support FP8 dtypes directly).
    """

    # FP8 E5M2 supported (E4M3FN blocked at HLO -- different format than NKI E4M3)
    SUPPORTED_DTYPES = {"fp8_e5m2"}

    def __init__(self, args_dict, backend, *args, **kwargs):
        dtype = args_dict.get("dtype")
        if dtype not in self.SUPPORTED_DTYPES:
            raise NotImplementedError(
                f"NkiFp8GemmOp only supports {self.SUPPORTED_DTYPES}, got {dtype}"
            )
        super().__init__(args_dict, backend, *args, **kwargs)

    def prepare(self):
        # Map string dtype to torch FP8 dtype
        self.dtype = self.args_dict["dtype"]
        self.arg_type = self.args_dict["arg_type"]

        if self.arg_type == "default":
            self.M = self.args_dict["M"]
            self.K = self.args_dict["K"]
            self.N = self.args_dict["N"]
        elif self.arg_type == "llm":
            self.M = self.args_dict["num_tokens"]
            self.K = self.args_dict["hidden_size"]
            self.N = self.args_dict["new_hidden_size"]
        else:
            raise NotImplementedError

        if self.dtype == "fp8_e5m2":
            self.torch_dtype = torch.float8_e5m2
        else:
            raise NotImplementedError(f"Unsupported FP8 dtype: {self.dtype}")

        # Output is BF16 (PSUM accumulates in FP32, output as BF16)
        self.out_dtype = torch.bfloat16

        # FP8 inputs: a [M, K], b [K, N], a_t [K, M] (transposed)
        # NOTE: torch.randn does not support FP8. The benchmark framework
        # creates tensors via OpTensorInfo. For FP8, we override with BF16
        # allocation and cast in prepare or use a custom tensor creator.
        # Here we specify BF16 and will cast in the run function.
        self.input_tensor_info = {
            "a": OpTensorInfo(
                shape=[self.M, self.K],
                dtype=torch.bfloat16,  # Will be cast to FP8
                device=self.backend.get_torch_device_name(),
            ),
            "b": OpTensorInfo(
                shape=[self.K, self.N],
                dtype=torch.bfloat16,  # Will be cast to FP8
                device=self.backend.get_torch_device_name(),
            ),
            "a_t": OpTensorInfo(
                shape=[self.K, self.M],
                dtype=torch.bfloat16,  # Will be cast to FP8
                device=self.backend.get_torch_device_name(),
            ),
        }
        self.output_tensor_info = {
            "c": OpTensorInfo(
                shape=[self.M, self.N],
                dtype=self.out_dtype,
                device=self.backend.get_torch_device_name(),
            )
        }

        # Size calculations -- use FP8 sizes (1 byte per element) for inputs
        from core.utils import calc_tensor_size

        fp8_input_size = (self.M * self.K + self.K * self.N) * 1  # 1 byte per FP8
        self.input_tensor_size = fp8_input_size
        self.output_tensor_size = calc_tensor_size(self.output_tensor_info["c"])
        self.tensor_size = self.input_tensor_size + self.output_tensor_size
        self.read_bytes = self.input_tensor_size
        self.write_bytes = self.output_tensor_size
        self.io_bytes = self.read_bytes + self.write_bytes
        self.calc_flops = self.M * self.N * self.K * 2

        self._run_func = self.nki_fp8_gemm_run

    def nki_fp8_gemm_run(self, tensor_mapping):
        from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_kernel

        # Cast BF16 tensors to FP8 (torch.randn doesn't support FP8)
        a_t = tensor_mapping["a_t"].to(self.torch_dtype)  # [K, M]
        b = tensor_mapping["b"].to(self.torch_dtype)  # [K, N]

        c = nki_matmul_fp8_kernel(a_t, b)
        return c


class NkiFp8NoDoubleRowGemmOp(NkiFp8GemmOp):
    """FP8 GEMM using NKI kernel WITHOUT double_row (control).

    Same as NkiFp8GemmOp but uses nc_matmul without double_row perf_mode.
    Used to isolate the throughput gain from double_row specifically.
    """

    def prepare(self):
        super().prepare()
        self._run_func = self.nki_fp8_no_double_row_run

    def nki_fp8_no_double_row_run(self, tensor_mapping):
        from backends.NEURON.nki_kernels.matmul import (
            nki_matmul_fp8_no_double_row_kernel,
        )

        a_t = tensor_mapping["a_t"].to(self.torch_dtype)
        b = tensor_mapping["b"].to(self.torch_dtype)

        c = nki_matmul_fp8_no_double_row_kernel(a_t, b)
        return c


OP_MAPPING["torch"] = NeuronGemmOp
OP_MAPPING["nki"] = NkiGemmOp
OP_MAPPING["nki_fp8"] = NkiFp8GemmOp
OP_MAPPING["nki_fp8_no_dr"] = NkiFp8NoDoubleRowGemmOp


class NkiFp8DrApGemmOp(NkiFp8GemmOp):
    """FP8 GEMM with double_row via .ap() view (zero DMA overhead)."""

    def prepare(self):
        super().prepare()
        self._run_func = self.nki_fp8_dr_ap_run

    def nki_fp8_dr_ap_run(self, tensor_mapping):
        from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_dr_ap_kernel

        a_t = tensor_mapping["a_t"].to(self.torch_dtype)
        b = tensor_mapping["b"].to(self.torch_dtype)
        c = nki_matmul_fp8_dr_ap_kernel(a_t, b)
        return c


class NkiFp8DrDmaApGemmOp(NkiFp8GemmOp):
    """FP8 GEMM with double_row via single .ap() DMA gather."""

    def prepare(self):
        super().prepare()
        self._run_func = self.nki_fp8_dr_dma_ap_run

    def nki_fp8_dr_dma_ap_run(self, tensor_mapping):
        from backends.NEURON.nki_kernels.matmul import nki_matmul_fp8_dr_dma_ap_kernel

        a_t = tensor_mapping["a_t"].to(self.torch_dtype)
        b = tensor_mapping["b"].to(self.torch_dtype)
        c = nki_matmul_fp8_dr_dma_ap_kernel(a_t, b)
        return c


OP_MAPPING["nki_fp8_dr_ap"] = NkiFp8DrApGemmOp
OP_MAPPING["nki_fp8_dr_dma_ap"] = NkiFp8DrDmaApGemmOp
