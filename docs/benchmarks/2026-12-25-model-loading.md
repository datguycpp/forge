# Model loading: time and memory (F-19)

`models::load_model` on Qwen2.5-0.5B-Instruct (`model.safetensors`, 988,097,824 bytes of BF16, 290 tensors; 1.98 GB as F32). Apple M4 (10 cores, 24 GB), macOS 27.3, AppleClang 21.0.0, Release build.

**The machine was shared** with other builds (load average about 7 just after the runs). Read the times as rough.

Time is around the `load_model` call, as printed by `forge_model_dump "$FORGE_MODEL_DIR"`; threads are set with `FORGE_LOAD_THREADS`. Memory is from `/usr/bin/time -l`.

"Warm": the file is in the page cache; median of 5 (min–max). "Cold": before each run the file's pages were evicted with `msync(MS_INVALIDATE)` on a mapping of it, and `mincore` reported 0.00 of them resident; median of 3. This drops the file from the page cache but not whatever the storage device caches.

| threads | warm, s | cold, s |
|---|---|---|
| 1 | 0.61 (0.54–0.63) | 1.88 |
| 2 | 0.47 (0.41–0.70) | |
| 4 | 0.53 (0.50–0.66) | |
| 8 | 0.55 (0.52–0.63) | 0.95 |
| 10 | 0.50 (0.49–0.55) | |

- Eight threads halve the cold load (presumably because the page faults of the mapping then run in parallel; not examined). Warm, more than one thread gains little and the differences among 2 to 10 are within the noise. The default is at most 8.
- Peak resident set: 2.97 GB, the mapped file (0.99 GB) plus the F32 copy (1.98 GB). `time -l`'s "peak memory footprint", which leaves out the clean file pages, is 1.98 GB. The mapping is gone when `load_model` returns.

## Reading instead of mapping (F-27)

The loader now reads the weights in pieces with `pread()`. Same machine, file in the page cache, `forge --stats` with one generated token and `/usr/bin/time -l`, median of 3, load average about 5:

| | load time | maximum resident set | peak memory footprint |
|---|---|---|---|
| mapped (`2bd5524`) | 0.557 s | 3.01 GB | 2.04 GB |
| read (F-27) | 0.527 s | 2.04 GB | 2.04 GB |

The load time includes the tokenizer. The numbers above this section are from the mapped version. A cold load was not measured again.
