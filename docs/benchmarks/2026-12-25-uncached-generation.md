# Uncached generation speed (F-21): the "before" for Phase 5

Every step runs the decoder over the whole sequence (no KV cache, ADR 0015).

The numbers were taken together with those of the KV cache, in one session on the
same machine, and are in
[2026-12-25-kv-cache.md](2026-12-25-kv-cache.md) ("Before"). In short, on an
Apple M4: 24 tokens per second after a 10-token prompt, 5.4 after 226 tokens and
1.1 after 901.

`forge --no-cache` still runs this path. To measure it:

    python3 -I tools/compare_generation.py bench --model $FORGE_MODEL_DIR \
        --forge $BUILD/forge --no-cache
