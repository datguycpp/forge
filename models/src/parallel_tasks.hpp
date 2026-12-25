#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace forge::models::detail {

// Calls work(i) once for every i in [0, count) on up to `threads` threads, the
// caller's included. Joins them all, then rethrows the first exception.
inline void run_parallel(std::size_t count, int threads,
                         const std::function<void(std::size_t)>& work) {
  if (count == 0) return;
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto loop = [&] {
    try {
      for (std::size_t i = next++; i < count; i = next++) {
        work(i);
      }
    } catch (...) {
      const std::lock_guard lock(error_mutex);
      if (!error) error = std::current_exception();
    }
  };
  // std::jthread is missing from Apple's libc++: join by hand.
  struct Joined {
    std::vector<std::thread> threads;
    ~Joined() {
      for (std::thread& t : threads) t.join();
    }
  };
  {
    Joined helpers;
    if (threads > 1) {
      helpers.threads.reserve(static_cast<std::size_t>(threads - 1));
    }
    for (int i = 1; i < threads; ++i) {
      try {
        helpers.threads.emplace_back(loop);
      } catch (const std::system_error&) {
        break;  // fewer threads do the same work
      }
    }
    loop();
  }
  if (error) std::rethrow_exception(error);
}

}  // namespace forge::models::detail
