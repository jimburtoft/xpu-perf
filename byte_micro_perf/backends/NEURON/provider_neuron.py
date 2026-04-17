import importlib.metadata

NEURON_PROVIDER = {}

# torch_neuronx -- core Neuron PyTorch integration
try:
    import torch_neuronx

    NEURON_PROVIDER["torch_neuronx"] = {"torch_neuronx": torch_neuronx.__version__}
except Exception:
    pass

# neuronx-cc -- Neuron compiler
try:
    NEURON_PROVIDER["neuronx_cc"] = {
        "neuronx_cc": importlib.metadata.version("neuronx-cc")
    }
except Exception:
    pass

# neuronx-distributed -- distributed training/inference
try:
    NEURON_PROVIDER["neuronx_distributed"] = {
        "neuronx_distributed": importlib.metadata.version("neuronx-distributed")
    }
except Exception:
    pass

# neuronx-distributed-inference -- NxDI
try:
    NEURON_PROVIDER["neuronx_distributed_inference"] = {
        "neuronx_distributed_inference": importlib.metadata.version(
            "neuronx-distributed-inference"
        )
    }
except Exception:
    pass
