import os
import sys
import json
import pathlib
import subprocess
import importlib.metadata

import torch
import torch.distributed as dist

FILE_DIR = pathlib.Path(__file__).parent.absolute()
BACKEND_DIR = FILE_DIR.parent
MICRO_PERF_DIR = BACKEND_DIR.parent

sys.path.insert(0, str(MICRO_PERF_DIR))

from core.backend import Backend
from core.utils import logger

try:
    from backends.NEURON.provider_neuron import NEURON_PROVIDER
except Exception:
    NEURON_PROVIDER = {}

try:
    from backends.NEURON.env_neuron import NEURON_ENV
except Exception:
    NEURON_ENV = {}


# HBM specs per NeuronCore generation / LNC configuration.
# Used as fallback when runtime queries are not available.
# Format: {instance_prefix: {lnc_mode: (hbm_per_core_bytes, core_type_str)}}
_NEURON_HBM_SPECS = {
    "trn2": {
        2: (24 * (1024**3), "NeuronCore-v3"),  # LNC=2: 24 GB per logical core
        1: (12 * (1024**3), "NeuronCore-v3"),  # LNC=1: 12 GB per logical core (shared)
    },
    "trn1": {
        2: (16 * (1024**3), "NeuronCore-v2"),
        1: (8 * (1024**3), "NeuronCore-v2"),
    },
    "inf2": {
        2: (16 * (1024**3), "NeuronCore-v2"),
        1: (8 * (1024**3), "NeuronCore-v2"),
    },
}


def _get_neuron_device_count():
    """Get the number of visible NeuronCores via neuron-ls."""
    try:
        result = subprocess.run(
            ["neuron-ls", "--json-output"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            total_nc = 0
            for device in data:
                total_nc += device.get("nc_count", 0)
            return total_nc
    except Exception:
        pass

    # Fallback: try NEURON_RT_VISIBLE_CORES
    visible = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if visible:
        parts = visible.split(",")
        count = 0
        for part in parts:
            if "-" in part:
                lo, hi = part.split("-")
                count += int(hi) - int(lo) + 1
            else:
                count += 1
        return count

    return 1  # absolute fallback


def _get_instance_type():
    """Detect instance type prefix (trn2, trn1, inf2) from EC2 metadata or neuron-ls."""
    # Try EC2 metadata (IMDSv2)
    try:
        token_result = subprocess.run(
            [
                "curl",
                "-s",
                "-X",
                "PUT",
                "http://169.254.169.254/latest/api/token",
                "-H",
                "X-aws-ec2-metadata-token-ttl-seconds: 21600",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        token = token_result.stdout.strip()
        if token:
            itype_result = subprocess.run(
                [
                    "curl",
                    "-s",
                    "http://169.254.169.254/latest/meta-data/instance-type",
                    "-H",
                    f"X-aws-ec2-metadata-token: {token}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            itype = itype_result.stdout.strip()
            if itype:
                # e.g. "trn2.3xlarge" -> "trn2"
                prefix = itype.split(".")[0]
                return prefix, itype
    except Exception:
        pass

    # Fallback: infer from neuron-ls device type
    try:
        result = subprocess.run(
            ["neuron-ls", "--json-output"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            if data:
                # Check neuron_device field if available
                nd = data[0].get("neuron_device", "")
                if "trn2" in str(nd).lower():
                    return "trn2", "trn2.unknown"
                elif "trn1" in str(nd).lower():
                    return "trn1", "trn1.unknown"
                elif "inf2" in str(nd).lower():
                    return "inf2", "inf2.unknown"
    except Exception:
        pass

    return "unknown", "unknown"


def _get_lnc_mode():
    """Get the current LNC (Logical NeuronCore) configuration."""
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "")
    if lnc in ("1", "2"):
        return int(lnc)

    # Read from /etc/environment as fallback
    try:
        with open("/etc/environment", "r") as f:
            for line in f:
                if line.strip().startswith("NEURON_LOGICAL_NC_CONFIG="):
                    val = line.strip().split("=", 1)[1]
                    if val in ("1", "2"):
                        return int(val)
    except Exception:
        pass

    return 2  # default LNC=2


def _get_neuronx_cc_version():
    """Get neuronx-cc compiler version."""
    try:
        result = subprocess.run(
            ["neuronx-cc", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        # Output format: "NeuronX Compiler version X.Y.Z+hash"
        for line in result.stdout.split("\n"):
            if "version" in line.lower():
                parts = line.strip().split()
                for part in parts:
                    if part[0].isdigit():
                        return part
    except Exception:
        pass

    try:
        return importlib.metadata.version("neuronx-cc")
    except Exception:
        return "unknown"


def _get_torch_neuronx_version():
    """Get torch-neuronx version."""
    try:
        import torch_neuronx

        return torch_neuronx.__version__
    except Exception:
        pass
    try:
        return importlib.metadata.version("torch-neuronx")
    except Exception:
        return "unknown"


class BackendNEURON(Backend):
    def __init__(self):
        self._instance_prefix, self._instance_type = _get_instance_type()
        self._lnc_mode = _get_lnc_mode()
        self._device_count = _get_neuron_device_count()

        # Determine HBM per core and core type
        specs = _NEURON_HBM_SPECS.get(self._instance_prefix, {})
        lnc_specs = specs.get(self._lnc_mode, (16 * (1024**3), "NeuronCore-v2"))
        self._hbm_per_core = lnc_specs[0]
        self._core_type = lnc_specs[1]

        # Track current device ordinal
        self._current_device = 0

        super().__init__()

    def get_backend_info(self):
        info_dict = {}

        info_dict["device_name"] = self._core_type
        info_dict["device_count"] = self._device_count

        info_dict["device_memory_mb"] = self._hbm_per_core / (1024**2)

        info_dict["instance_type"] = self._instance_type
        info_dict["lnc_mode"] = self._lnc_mode

        info_dict["torch_version"] = torch.__version__
        info_dict["torch_neuronx_version"] = _get_torch_neuronx_version()
        info_dict["neuronx_cc_version"] = _get_neuronx_cc_version()

        return info_dict

    def get_default_envs(self):
        return NEURON_ENV.get(self._instance_prefix, {})

    def get_provider_info(self):
        return NEURON_PROVIDER

    # ----------------------------------------------------------------
    # Device management
    # ----------------------------------------------------------------

    def get_torch_device_name(self):
        return "xla"

    def get_device_name(self, index=0):
        return self._core_type

    def get_device_properties(self, index=0):
        return {
            "total_memory": self._hbm_per_core,
            "core_type": self._core_type,
            "lnc_mode": self._lnc_mode,
            "instance_type": self._instance_type,
        }

    def get_mem_info(self, index=0):
        # XLA does not provide fine-grained memory queries like CUDA.
        # Return total HBM as both free and total. The framework uses
        # free memory to decide how many tensor copies to allocate;
        # overestimating free memory is safe (the framework clamps to
        # actual availability and catches OOM).
        return (self._hbm_per_core, self._hbm_per_core)

    def get_device_count(self):
        return self._device_count, list(range(self._device_count))

    def set_device(self, index: int):
        self._current_device = index
        # Restrict this process to a single NeuronCore by setting
        # NEURON_RT_VISIBLE_CORES before any XLA device initialisation.
        # The framework calls set_device(rank) early in each spawned
        # worker (compute_infer_loop / xccl_infer_loop) before tensors
        # are created, so the env var takes effect for the runtime init.
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(index)

    def get_device(self):
        return self._current_device

    def device_synchronize(self):
        try:
            import torch_xla.core.xla_model as xm

            xm.mark_step()
            xm.wait_device_ops()
        except ImportError:
            # torch_xla not available (e.g., running on local dev machine)
            pass

    def empty_cache(self):
        try:
            import torch_xla.core.xla_model as xm

            # XLA manages its own memory; no direct cache clearing API.
            # mark_step ensures pending ops are flushed.
            xm.mark_step()
        except ImportError:
            pass

    # ----------------------------------------------------------------
    # CCL (Collective Communication)
    # ----------------------------------------------------------------

    def get_dist_module(self):
        return dist

    def get_dist_backend(self):
        return "xla"

    # ----------------------------------------------------------------
    # Timing -- use base class core_perf() (wall-clock with device_synchronize)
    # No override needed. The base Backend.core_perf() calls:
    #   device_synchronize() -> warmup loop -> device_synchronize()
    #   -> time.perf_counter_ns() -> timed loop -> device_synchronize()
    #   -> elapsed_ns
    # This is accurate for Neuron once device_synchronize() is correct.
    # ----------------------------------------------------------------

    # ----------------------------------------------------------------
    # perf() override -- cap max_data_cnt for XLA
    #
    # XLA + Neuron compiles the entire tensor-creation graph (including
    # .clone() calls) into one HLO module. The base class creates up to
    # ~87 000 tensor copies for small ops, which produces a gigantic HLO
    # graph that takes 30+ minutes to compile. Capping max_data_cnt to a
    # small number keeps compilation fast while still exercising the
    # timed loop.
    # ----------------------------------------------------------------
    _MAX_DATA_CNT = 8  # max tensor copies for XLA graph compilation

    def perf(self, op_instance, profiling=True):
        import math
        import time
        import random
        import traceback

        tensor_size = op_instance.tensor_size
        device_mem_info = self.get_mem_info()
        avail_memory = device_mem_info[0]

        assume_avail_bytes = int(avail_memory * 0.9)
        assume_cache_size = 1 * (1024**3)

        latency_us = 0.0
        kernel_mapping = {}

        try:
            min_test_iters = 10
            sleep_time = 0.2
            max_test_time = 1e6
            max_data_cnt = 1
            if not op_instance.is_concurrent:
                if tensor_size > assume_avail_bytes:
                    raise RuntimeError("Not enough memory to run the op")
                elif 2 * tensor_size > assume_avail_bytes:
                    max_data_cnt = 1
                elif tensor_size > assume_cache_size:
                    max_data_cnt = 2
                else:
                    max_data_cnt = min(
                        math.floor(
                            max(assume_avail_bytes, assume_cache_size) / tensor_size
                        ),
                        math.floor(assume_cache_size / tensor_size),
                    )

            # Cap for XLA -- avoids gigantic HLO graphs
            max_data_cnt = min(max_data_cnt, self._MAX_DATA_CNT)

            tensor_list = op_instance.create_tensors(max_data_cnt)
            random.shuffle(tensor_list)

            latency_us, _ = self.core_perf(
                op_instance, 2, 2, tensor_list, profiling=False
            )
            prefer_iters = min(max(int(max_test_time / latency_us), 2), min_test_iters)
            if op_instance.group_size > 1:
                dist_module = self.get_dist_module()
                prefer_iters_list = [None for _ in range(op_instance.group_size)]
                dist_module.all_gather_object(
                    prefer_iters_list, prefer_iters, group=op_instance.op_group
                )
                prefer_iters = max(prefer_iters_list)
            time.sleep(sleep_time)
            latency_us, kernel_mapping = self.core_perf(
                op_instance, 2, prefer_iters, tensor_list, profiling=profiling
            )

            del tensor_list
            self.empty_cache()
        except Exception as e:
            traceback.print_exc()
            # After an XLA OOM or device error, the NeuronCore may be in a
            # corrupted state.  Attempt to recover so subsequent ops in this
            # subprocess can still run.
            self._recover_xla_device()

        return op_instance.summary(latency_us, kernel_mapping)

    def _recover_xla_device(self):
        """Best-effort recovery after an XLA/Neuron OOM or device error.

        XLA keeps per-process device state. After an OOM RuntimeError from
        xm.wait_device_ops(), subsequent XLA operations on the same device
        can also fail because the runtime's internal buffers are in an
        inconsistent state.

        We attempt to flush pending work and force-release XLA tensors via
        garbage collection. This is not guaranteed to work for all failure
        modes, but it lets the subprocess survive for the next op in many
        cases.
        """
        import gc

        try:
            import torch_xla.core.xla_model as xm

            # Flush any remaining pending ops (may raise again; ignore)
            try:
                xm.mark_step()
            except Exception:
                pass

            # Force Python GC to release XLA tensor handles, freeing HBM
            gc.collect()

            # Try a trivial XLA op to confirm the device is responsive
            try:
                dev = xm.xla_device()
                probe = torch.tensor([1.0], device=dev)
                xm.mark_step()
                xm.wait_device_ops()
                del probe
            except Exception:
                print(
                    "[NEURON] WARNING: XLA device recovery failed; "
                    "subsequent ops in this subprocess may also fail."
                )
        except ImportError:
            pass
