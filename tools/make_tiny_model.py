"""Writes the tiny model directories of tests/data/tiny_model/.

    python -I tools/make_tiny_model.py tests/data/tiny_model

Two Qwen2 models with random weights: `tied` (BF16, grouped-query, vocab 2000,
so that the F-18 tokenizer fixture's ids fit) and `untied` (F32, one KV head per
query head, with lm_head). Each has config.json, generation_config.json, model.safetensors,
prompts.json, greedy.txt and reference/, the F64 hidden states and logits from
the forward pass in reference_qwen2.py. Needs NumPy only. The output is a
function of the seeds; the reference values may differ in their last bits
between BLAS libraries.
"""

import json
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference_qwen2 as ref  # noqa: E402

GREEDY_TOKENS = 16
# The greedy continuation must not depend on rounding.
MIN_GAP = 1e-2


class Model:
    def __init__(
        self,
        name,
        seed,
        dtype,
        tied,
        vocab,
        d,
        layers,
        heads,
        kv_heads,
        ffn,
        prompts,
        rms_norm_eps=1e-06,
        rope_theta=10000.0,
    ):
        self.name, self.seed, self.dtype, self.tied = name, seed, dtype, tied
        self.vocab, self.d, self.layers = vocab, d, layers
        self.heads, self.kv_heads, self.ffn = heads, kv_heads, ffn
        self.prompts = prompts
        self.rms_norm_eps, self.rope_theta = rms_norm_eps, rope_theta

    def config(self):
        return {
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "hidden_act": "silu",
            "vocab_size": self.vocab,
            "hidden_size": self.d,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "intermediate_size": self.ffn,
            "max_position_embeddings": 128,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "tie_word_embeddings": self.tied,
            "torch_dtype": {"BF16": "bfloat16", "F32": "float32"}[self.dtype],
        }

    def tensors(self):
        rng = np.random.default_rng(self.seed)
        d, kv = self.d, self.kv_heads * (self.d // self.heads)

        def draw(shape, scale, shift=0.0):
            return (shift + scale * rng.standard_normal(shape)).astype(np.float32)

        def matrix(out, in_):
            return draw((out, in_), 1.0 / np.sqrt(in_))

        t = {"model.embed_tokens.weight": draw((self.vocab, d), 1.0)}
        for layer in range(self.layers):
            p = f"model.layers.{layer}."
            t[p + "self_attn.q_proj.weight"] = matrix(d, d)
            t[p + "self_attn.q_proj.bias"] = draw(d, 0.5)
            t[p + "self_attn.k_proj.weight"] = matrix(kv, d)
            t[p + "self_attn.k_proj.bias"] = draw(kv, 0.5)
            t[p + "self_attn.v_proj.weight"] = matrix(kv, d)
            t[p + "self_attn.v_proj.bias"] = draw(kv, 0.5)
            t[p + "self_attn.o_proj.weight"] = matrix(d, d)
            t[p + "mlp.gate_proj.weight"] = matrix(self.ffn, d)
            t[p + "mlp.up_proj.weight"] = matrix(self.ffn, d)
            t[p + "mlp.down_proj.weight"] = matrix(d, self.ffn)
            t[p + "input_layernorm.weight"] = draw(d, 0.25, 1.0)
            t[p + "post_attention_layernorm.weight"] = draw(d, 0.25, 1.0)
        t["model.norm.weight"] = draw(d, 0.25, 1.0)
        if not self.tied:
            t["lm_head.weight"] = draw((self.vocab, d), 1.0)
        return t


def encode(values, dtype):
    if dtype == "F32":
        return values.astype("<f4").tobytes()
    # Round to the nearest BF16, ties to even.
    bits = values.astype("<f4").view("<u4").astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()


def write_safetensors(path, tensors, dtype):
    header, blobs, offset = {}, [], 0
    for name, values in tensors.items():
        blob = encode(values, dtype)
        header[name] = {
            "dtype": dtype,
            "shape": list(values.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def greedy(directory, config, ids):
    """Continues ids by argmax, recomputing the whole sequence every step."""
    sequence, smallest = list(ids), np.inf
    for _ in range(GREEDY_TOKENS):
        last = {}

        def store(_name, stage, x):
            if stage == config["num_hidden_layers"] + 1:
                last["x"] = x[-1]

        head = ref.forward(directory, [("g", sequence)], store)
        logits = head @ last["x"]
        second, first = np.sort(logits)[-2:]
        smallest = min(smallest, first - second)
        sequence.append(int(np.argmax(logits)))
    assert smallest > MIN_GAP, f"greedy gap {smallest} is too small: change the seed"
    return sequence[len(ids) :], smallest


def write(model, root):
    directory = root / model.name
    directory.mkdir(parents=True, exist_ok=True)
    config = model.config()
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    eos = [1971, 1969] if model.vocab > 1971 else [2, 1]
    generation = {"bos_token_id": eos[1], "eos_token_id": eos, "do_sample": False}
    (directory / "generation_config.json").write_text(json.dumps(generation, indent=2) + "\n")
    write_safetensors(directory / "model.safetensors", model.tensors(), model.dtype)
    prompts = [{"name": n, "ids": ids} for n, ids in model.prompts]
    (directory / "prompts.json").write_text(json.dumps(prompts) + "\n")

    ref.run_reference(directory, model.prompts, directory / "reference")
    name, ids = model.prompts[-1]
    continuation, gap = greedy(directory, config, ids)
    (directory / "greedy.txt").write_text(
        " ".join(["prompt", *map(str, ids)])
        + "\n"
        + " ".join(["continuation", *map(str, continuation)])
        + "\n"
    )
    size = (directory / "model.safetensors").stat().st_size
    print(f"{model.name}: {size} bytes, smallest greedy gap {gap:.3g}, continues {continuation}")


def main():
    root = pathlib.Path(sys.argv[1])
    write(
        Model(
            "tied", 19, "BF16", True, 2000, 16, 3, 4, 2, 24,
            [("one", [1812]), ("short", [1812, 0, 1999]), ("mixed", [1970, 72, 258, 1816, 5, 5, 1971, 40])],
        ),
        root,
    )
    write(
        Model(
            # Ungrouped: q, k and v have one shape, so only values tell them apart.
            "untied", 20, "F32", False, 257, 12, 2, 3, 3, 20,
            [("one", [256]), ("short", [3, 0, 200]), ("mixed", [1, 72, 250, 16, 5, 5, 2, 40])],
            rms_norm_eps=1e-2,
            rope_theta=500.0,
        ),
        root,
    )


if __name__ == "__main__":
    main()
