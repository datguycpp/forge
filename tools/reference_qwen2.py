"""F64 reference for FORGE's Qwen2 decoder, and transformers runs to check it.

The `reference` forward pass is written from the architecture, in NumPy
float64 throughout (RoPE angles, softmax and RMSNorm included), with its own
Safetensors reader. It shares no code with FORGE or transformers. It needs only
NumPy. Run it with -I:

    python -I tools/reference_qwen2.py prompts     MODEL_DIR PROMPTS.json
    python -I tools/reference_qwen2.py reference   MODEL_DIR PROMPTS.json OUT
    python -I tools/reference_qwen2.py transformers MODEL_DIR PROMPTS.json OUT \
        --mode f32|f64|f64-patched

`prompts` needs the tokenizers package, `transformers` needs torch and
transformers. They run offline.

Output format ("forge-reference 1"), also written by forge_model_dump:
  manifest.txt   line 1 "forge-reference 1"; "dtype f64" or "dtype f32";
                 "model VOCAB D_MODEL LAYERS"; then one line per prompt:
                 "prompt NAME S ID..."
  NAME.hidden    little-endian [LAYERS + 2, S, D_MODEL]: the embedding output,
                 every layer's output, the final norm
  NAME.logits    little-endian [S, VOCAB]
"""

import argparse
import json
import pathlib
import struct
import sys

import numpy as np

# --- files -------------------------------------------------------------------


class Safetensors:
    """BF16, F32 and F64 tensors of one file, returned as float64."""

    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        (size,) = struct.unpack("<Q", self.data[:8].tobytes())
        self.header = json.loads(self.data[8 : 8 + size].tobytes())
        self.header.pop("__metadata__", None)
        self.base = 8 + size

    def __contains__(self, name):
        return name in self.header

    def f64(self, name):
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        raw = self.data[self.base + begin : self.base + end]
        if entry["dtype"] == "BF16":
            bits = raw.view("<u2").astype(np.uint32) << 16
            values = bits.view(np.float32)
        else:
            values = raw.view({"F32": "<f4", "F64": "<f8"}[entry["dtype"]])
        return values.astype(np.float64).reshape(entry["shape"])


def load_config(model_dir):
    return json.loads((pathlib.Path(model_dir) / "config.json").read_text())


def read_prompts(path):
    return [(p["name"], p["ids"]) for p in json.loads(pathlib.Path(path).read_text())]


class Output:
    def __init__(self, out_dir, config, prompts, dtype):
        self.dir = pathlib.Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dtype = {"f64": "<f8", "f32": "<f4"}[dtype]
        lines = [
            "forge-reference 1",
            f"dtype {dtype}",
            f"model {config['vocab_size']} {config['hidden_size']} {config['num_hidden_layers']}",
        ]
        lines += [" ".join(["prompt", n, str(len(ids)), *map(str, ids)]) for n, ids in prompts]
        (self.dir / "manifest.txt").write_text("\n".join(lines) + "\n")
        self.shape = (config["num_hidden_layers"] + 2, config["hidden_size"])

    def hidden(self, name, s):
        stages, d = self.shape
        return np.memmap(self.dir / f"{name}.hidden", self.dtype, "w+", shape=(stages, s, d))

    def logits(self, name, chunks):
        with (self.dir / f"{name}.logits").open("wb") as out:
            for chunk in chunks:
                out.write(np.ascontiguousarray(chunk, self.dtype).tobytes())


# --- the F64 forward pass ----------------------------------------------------


def rmsnorm(x, gain, eps):
    return gain * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def rotate(x, base):
    """x: [S, heads, d_head] at positions 0 .. S-1, half-split rotation."""
    s, _, dh = x.shape
    half = dh // 2
    theta = base ** (-2.0 * np.arange(half, dtype=np.float64) / dh)
    angle = np.arange(s, dtype=np.float64)[:, None] * theta
    cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def attention(q, k, v):
    """[S, d_head] each; causal."""
    scores = (q @ k.T) * q.shape[1] ** -0.5
    s = scores.shape[0]
    scores[np.triu_indices(s, 1)] = -np.inf
    scores -= scores.max(axis=1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=1, keepdims=True)
    return scores @ v


class Layer:
    def __init__(self, st, index):
        p = f"model.layers.{index}."
        w = lambda n: st.f64(p + n)
        self.wq, self.bq = w("self_attn.q_proj.weight"), w("self_attn.q_proj.bias")
        self.wk, self.bk = w("self_attn.k_proj.weight"), w("self_attn.k_proj.bias")
        self.wv, self.bv = w("self_attn.v_proj.weight"), w("self_attn.v_proj.bias")
        self.wo = w("self_attn.o_proj.weight")
        self.gate, self.up = w("mlp.gate_proj.weight"), w("mlp.up_proj.weight")
        self.down = w("mlp.down_proj.weight")
        self.g1 = w("input_layernorm.weight")
        self.g2 = w("post_attention_layernorm.weight")

    def __call__(self, x, config):
        heads = config["num_attention_heads"]
        kv_heads = config["num_key_value_heads"]
        dh = config["hidden_size"] // heads
        eps, base = config["rms_norm_eps"], config["rope_theta"]
        s = x.shape[0]
        n1 = rmsnorm(x, self.g1, eps)
        q = rotate((n1 @ self.wq.T + self.bq).reshape(s, heads, dh), base)
        k = rotate((n1 @ self.wk.T + self.bk).reshape(s, kv_heads, dh), base)
        v = (n1 @ self.wv.T + self.bv).reshape(s, kv_heads, dh)
        group = heads // kv_heads
        merged = np.concatenate(
            [attention(q[:, h], k[:, h // group], v[:, h // group]) for h in range(heads)], axis=1
        )
        resid = x + merged @ self.wo.T
        n2 = rmsnorm(resid, self.g2, eps)
        gate = n2 @ self.gate.T
        with np.errstate(over="ignore"):
            act = gate / (1.0 + np.exp(-gate))
        return resid + (act * (n2 @ self.up.T)) @ self.down.T


def forward(model_dir, prompts, store):
    """store(name, stage, x) gets every stage [S, d]; returns the head matrix.

    Layers are read one at a time and dropped, so the memory is one layer, the
    embedding and the activations. The logits of a prompt are
    final_norm @ head.T.
    """
    config = load_config(model_dir)
    st = Safetensors(pathlib.Path(model_dir) / "model.safetensors")
    embedding = st.f64("model.embed_tokens.weight")
    xs = {}
    for name, ids in prompts:
        xs[name] = embedding[np.asarray(ids)]
        store(name, 0, xs[name])
    layers = config["num_hidden_layers"]
    for index in range(layers):
        layer = Layer(st, index)
        for name, _ in prompts:
            xs[name] = layer(xs[name], config)
            store(name, index + 1, xs[name])
        print(f"layer {index + 1}/{layers}", file=sys.stderr, flush=True)
    gain = st.f64("model.norm.weight")
    for name, _ in prompts:
        store(name, layers + 1, rmsnorm(xs[name], gain, config["rms_norm_eps"]))
    return embedding if config["tie_word_embeddings"] else st.f64("lm_head.weight")


CHUNK = 64  # positions per logits block


def run_reference(model_dir, prompts, out_dir):
    config = load_config(model_dir)
    out = Output(out_dir, config, prompts, "f64")
    hidden = {n: out.hidden(n, len(ids)) for n, ids in prompts}

    def store(name, stage, x):
        hidden[name][stage] = x

    head = forward(model_dir, prompts, store)
    for name, ids in prompts:
        final = np.array(hidden[name][-1])
        out.logits(name, (final[i : i + CHUNK] @ head.T for i in range(0, len(ids), CHUNK)))
    print(f"numpy {np.__version__}, float64: wrote {len(prompts)} prompts")


# --- transformers ------------------------------------------------------------


def patch_float32_spots():
    """Replace the three places transformers 5.27.1 computes in float32."""
    import torch
    from transformers.models.qwen2 import modeling_qwen2 as m

    def rms(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(variance + self.variance_epsilon))

    def rope(self, x, position_ids):
        config = self.config
        base = config.rope_parameters["rope_theta"]
        dim = config.hidden_size // config.num_attention_heads
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        freqs = position_ids[..., None].double() * inv
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key = m.repeat_kv(key, module.num_key_value_groups)
        value = m.repeat_kv(value, module.num_key_value_groups)
        weights = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            weights = weights + attention_mask
        weights = torch.softmax(weights, dim=-1, dtype=torch.float64)
        return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights

    m.Qwen2RMSNorm.forward = rms
    m.Qwen2RotaryEmbedding.forward = rope
    m.eager_attention_forward = eager


def run_transformers(model_dir, prompts, out_dir, mode):
    import torch
    import transformers

    if mode == "f64-patched":
        patch_float32_spots()
    dtype = torch.float32 if mode == "f32" else torch.float64
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager", local_files_only=True
    ).eval()
    assert {p.dtype for p in model.parameters()} == {dtype}
    out = Output(out_dir, load_config(model_dir), prompts, "f32" if mode == "f32" else "f64")

    current = {}

    def hook(stage):
        def keep(_module, _inputs, output):
            x = output[0] if isinstance(output, tuple) else output
            current["hidden"][stage] = x[0].numpy()

        return keep

    base = model.model
    base.embed_tokens.register_forward_hook(hook(0))
    for i, layer in enumerate(base.layers):
        layer.register_forward_hook(hook(i + 1))
    base.norm.register_forward_hook(hook(len(base.layers) + 1))

    with torch.inference_mode():
        for name, ids in prompts:
            current["hidden"] = out.hidden(name, len(ids))
            last = base(torch.tensor([ids]), use_cache=False).last_hidden_state
            out.logits(
                name,
                (
                    model.lm_head(last[0, i : i + CHUNK]).numpy()
                    for i in range(0, len(ids), CHUNK)
                ),
            )
            print(f"{name} done", file=sys.stderr, flush=True)
    print(
        f"transformers {transformers.__version__}, torch {torch.__version__}, "
        f"attention eager, mode {mode}: wrote {len(prompts)} prompts"
    )


# --- prompts -----------------------------------------------------------------

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

TEXTS = {
    "english": "The capital of France is",
    "chat": (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
        "Explain why the sky is blue in two sentences.<|im_end|>\n<|im_start|>assistant\n"
    ),
    "chinese": "今天天气很好，我们决定去公园散步。公园里有很多人，孩子们在草地上放风筝。",
    "code": (
        "def quicksort(items):\n    if len(items) <= 1:\n        return items\n"
        "    pivot, *rest = items\n    left = [x for x in rest if x < pivot]\n"
        "    right = [x for x in rest if x >= pivot]\n"
        "    return quicksort(left) + [pivot] + quicksort(right)\n"
    ),
    "numbers": "3.14159 2.71828 1.41421; 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377 =",
    "mixed": "Ship it 🚀🔥 — café, naïve, Привет, こんにちは, 안녕 ✅ 👩‍👩‍👧",
}


def run_prompts(model_dir, path):
    from tokenizers import Tokenizer

    model_dir = pathlib.Path(model_dir)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    prompts = [{"name": n, "ids": tok.encode(t).ids} for n, t in TEXTS.items()]
    prompts.append({"name": "single", "ids": [9707]})
    # The licence text shipped with the model is a long, stable input.
    long = tok.encode((model_dir / "LICENSE").read_text()).ids
    for n in (1024, 2048):
        assert len(long) >= n, f"the licence has only {len(long)} tokens"
        prompts.append({"name": f"long{n}", "ids": long[:n]})
    pathlib.Path(path).write_text(json.dumps(prompts))
    print(" ".join(f"{p['name']}={len(p['ids'])}" for p in prompts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prompts", "reference", "transformers"])
    parser.add_argument("model_dir")
    parser.add_argument("prompts")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--mode", choices=["f32", "f64", "f64-patched"], default="f32")
    parser.add_argument("--only", help="comma-separated prompt names")
    args = parser.parse_args()
    if args.command == "prompts":
        run_prompts(args.model_dir, args.prompts)
        return
    if args.out is None:
        parser.error("an output directory is needed")
    prompts = read_prompts(args.prompts)
    if args.only:
        prompts = [p for p in prompts if p[0] in args.only.split(",")]
    if args.command == "reference":
        run_reference(args.model_dir, prompts, args.out)
    else:
        run_transformers(args.model_dir, prompts, args.out, args.mode)


if __name__ == "__main__":
    main()
