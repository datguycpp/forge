# Uncached generation speed (F-21): the "before" for Phase 5

**No numbers yet.** The table below is filled from a run on an otherwise idle
machine.

Every step runs the decoder over the whole sequence (no KV cache, ADR 0015).

## Command

From the repository root, with a Release build in `$BUILD` and nothing else
running:

    cmake -S . -B $BUILD -DCMAKE_BUILD_TYPE=Release
    cmake --build $BUILD --parallel
    python3 -I tools/compare_generation.py bench --model $FORGE_MODEL_DIR \
        --forge $BUILD/forge

It runs `forge --raw --prompt - --greedy --repetition-penalty 1.1
--max-tokens 32 --stats` three times each on one sentence repeated 1, 25 and
100 times, and prints the table's rows.

## Run

| Field | Value |
|---|---|
| Commit | |
| Model | Qwen2.5-0.5B-Instruct |
| Machine, memory | |
| OS, compiler | |
| Threads | default |

## Results

| repeats | prompt tokens | trial | load average | load s | first token s | tokens/s after the first | generation s | peak MiB |
|---|---|---|---|---|---|---|---|---|

## Reading the table

- `first token s` is one forward pass over the prompt plus one sampling step.
- `tokens/s after the first` is an average over 31 steps, over which the
  sequence grows by 31 tokens.
- `peak MiB` is the process's maximum resident set, model loading included.
