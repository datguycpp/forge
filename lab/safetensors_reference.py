"""Reference hashes for tests/formats/real_model_test.cpp.

Reads tensors with safetensors + torch, converts to float32 with torch,
transposes with numpy, and prints FNV-1a 64 over the little-endian bytes as
C++ initialisers. Usage: python -I safetensors_reference.py MODEL_DIR
"""

import os
import sys

import numpy as np
from safetensors import safe_open

NAMES = [
    "model.norm.weight",
    "model.layers.0.self_attn.q_proj.bias",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.11.self_attn.o_proj.weight",
    "model.layers.23.mlp.down_proj.weight",
    "model.layers.23.mlp.gate_proj.weight",
]


def fnv1a64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def main() -> None:
    path = os.path.join(sys.argv[1], "model.safetensors")
    with safe_open(path, framework="pt", device="cpu") as f:
        for name in NAMES:
            a = f.get_tensor(name).float().numpy().astype("<f4")
            shape = ", ".join(str(d) for d in a.shape)
            linear = fnv1a64(np.ascontiguousarray(a).tobytes())
            transposed = fnv1a64(a.T.tobytes()) if a.ndim == 2 else 0
            print(f'{{"{name}", {{{shape}}}, {linear}ULL, {transposed}ULL}},')


if __name__ == "__main__":
    main()
