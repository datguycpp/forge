#include "thread_pool.hpp"

#include <unistd.h>

#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <new>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>

#include <cstddef>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace forge::cpu {
namespace {

struct Pool {
  const pid_t owner = getpid();
  std::atomic<bool> busy{false};
  std::mutex mu;
  std::condition_variable work;
  std::condition_variable done;

  // All below are guarded by mu, except `next`.
  int spawned = 0;
  std::uint64_t generation = 0;
  ChunkFn fn = nullptr;
  void* ctx = nullptr;
  int chunks = 0;
  int helpers = 0;  // workers taking part in the current job
  int running = 0;  // helpers that have not finished
  std::fenv_t env{};
  std::atomic<int> next{0};

  void drain(ChunkFn f, void* c, int total) noexcept {
    for (int i = next.fetch_add(1); i < total; i = next.fetch_add(1)) f(c, i);
  }

  void worker(int index, std::uint64_t seen) noexcept {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
      work.wait(lock, [&] { return generation != seen; });
      seen = generation;
      if (index >= helpers) continue;
      const ChunkFn f = fn;
      void* const c = ctx;
      const int total = chunks;
      const std::fenv_t caller_env = env;
      lock.unlock();
      std::fesetenv(&caller_env);
      drain(f, c, total);
      lock.lock();
      if (--running == 0) done.notify_one();
    }
  }

  // Called with mu held.
  void grow(int wanted) noexcept {
    while (spawned < wanted) {
      try {
        std::thread(&Pool::worker, this, spawned, generation).detach();
      } catch (...) {
        return;  // run with the workers we have
      }
      ++spawned;
    }
  }
};

// Never destroyed: the detached workers sleep on its condition variable until
// the process ends, so nothing runs against a dead object during exit, even a
// call made from another static destructor.
Pool* pool() noexcept {
  static Pool* const instance = new (std::nothrow) Pool;
  return instance;
}

void run_serial(int chunks, ChunkFn fn, void* ctx) noexcept {
  for (int i = 0; i < chunks; ++i) fn(ctx, i);
}

}  // namespace

void parallel_chunks(int threads, int chunks, ChunkFn fn, void* ctx) noexcept {
  if (threads <= 1 || chunks <= 1) {
    run_serial(chunks, fn, ctx);
    return;
  }
  Pool* const p = pool();
  if (p == nullptr || p->owner != getpid() || p->busy.exchange(true)) {
    run_serial(chunks, fn, ctx);
    return;
  }
  {
    std::unique_lock<std::mutex> lock(p->mu);
    int helpers = threads < kMaxThreads ? threads : kMaxThreads;
    helpers = (helpers < chunks ? helpers : chunks) - 1;
    p->grow(helpers);
    helpers = helpers < p->spawned ? helpers : p->spawned;
    p->fn = fn;
    p->ctx = ctx;
    p->chunks = chunks;
    p->helpers = helpers;
    p->running = helpers;
    std::fegetenv(&p->env);
    p->next.store(0);
    ++p->generation;
    lock.unlock();
    p->work.notify_all();
    p->drain(fn, ctx, chunks);
    lock.lock();
    p->done.wait(lock, [p] { return p->running == 0; });
  }
  p->busy.store(false);
}

void reserve_workers(int threads) noexcept {
  if (threads <= 1) return;
  Pool* const p = pool();
  if (p == nullptr || p->owner != getpid()) return;
  const std::lock_guard<std::mutex> lock(p->mu);
  p->grow((threads < kMaxThreads ? threads : kMaxThreads) - 1);
}

int default_thread_count(bool all_cores) noexcept {
  int count = 0;
  bool logical = true;  // false once `count` is known to be physical cores
#if defined(__APPLE__)
  std::size_t size = sizeof count;
  const char* const name =
      all_cores ? "hw.physicalcpu" : "hw.perflevel0.physicalcpu";
  if (sysctlbyname(name, &count, &size, nullptr, 0) != 0) count = 0;
  logical = count <= 0;
#elif defined(__linux__)
  static_cast<void>(all_cores);  // the affinity mask is all we are told
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof set, &set) == 0) count = CPU_COUNT(&set);
#endif
  if (count <= 0) {
    count = static_cast<int>(std::thread::hardware_concurrency());
  }
#if defined(__x86_64__)
  // Logical CPUs are usually two per core, and two threads on one core share
  // its multiply-add units.
  if (logical) count /= 2;
#else
  static_cast<void>(logical);
#endif
  if (count < 1) return 1;
  return count < 8 ? count : 8;
}

}  // namespace forge::cpu
