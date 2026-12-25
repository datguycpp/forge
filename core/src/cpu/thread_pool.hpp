#pragma once

// Internal: a small persistent worker pool (ADR 0009). It owns no numerical
// state; callers must split their work so that results cannot depend on which
// thread ran which chunk.

namespace forge::cpu {

using ChunkFn = void (*)(void* ctx, int chunk) noexcept;

// Upper bound on threads per call, the caller included.
inline constexpr int kMaxThreads = 64;

// Runs fn(ctx, c) once for every c in [0, chunks), on the calling thread and
// up to threads - 1 workers, and returns when all of them have finished.
// Workers run under the caller's floating-point environment. If the pool is in
// use (a concurrent or nested call), was created in a parent process, or cannot
// start threads, the caller runs every chunk itself: this never blocks on
// another call and never throws. threads <= 1 does not touch the pool.
void parallel_chunks(int threads, int chunks, ChunkFn fn, void* ctx) noexcept;

// Starts the workers a call with this many threads needs, so that no later one
// has to (starting a thread allocates). Does nothing where parallel_chunks
// would not use the pool.
void reserve_workers(int threads) noexcept;

// Performance-core count where the OS tells us, otherwise a conservative
// estimate from the usable logical CPUs; at most 8. all_cores counts the
// efficiency cores too, on macOS: an SME machine gains from the SME unit and
// memory path of their cluster.
int default_thread_count(bool all_cores) noexcept;

}  // namespace forge::cpu
