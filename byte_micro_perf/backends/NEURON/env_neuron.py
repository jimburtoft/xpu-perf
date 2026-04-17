import os

# Per-device-type default environment variables for Neuron.
# Keys are device names as returned by get_backend_info()["device_name"].
# Values set here become defaults; pre-existing env vars take priority.
NEURON_ENV = {
    # trn2 NeuronCore-v3
    "trn2": {
        # Ensure matmult auto-cast for FP32 performance (SDK 2.27+ regression fix)
        "NEURON_CC_FLAGS": "--auto-cast=matmult",
    },
    # inf2 NeuronCore-v2
    "inf2": {
        "NEURON_CC_FLAGS": "--auto-cast=matmult",
    },
}
