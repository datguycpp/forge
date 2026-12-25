#include "parallel_tasks.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace forge::models::detail {
namespace {

TEST(ParallelTasks, EveryIndexExactlyOnce) {
  constexpr std::size_t kCount = 1000;
  for (int threads : {1, 3, 16}) {
    SCOPED_TRACE(threads);
    std::vector<std::atomic<int>> hits(kCount);
    for (std::atomic<int>& h : hits) h.store(0, std::memory_order_relaxed);
    run_parallel(kCount, threads, [&](std::size_t i) {
      hits[i].fetch_add(1, std::memory_order_relaxed);
    });
    for (std::size_t i = 0; i < kCount; ++i) {
      EXPECT_EQ(hits[i].load(std::memory_order_relaxed), 1) << "index " << i;
    }
  }
}

TEST(ParallelTasks, CountZeroCallsNothing) {
  for (int threads : {1, 4}) {
    SCOPED_TRACE(threads);
    std::atomic<std::size_t> calls{0};
    run_parallel(0, threads, [&](std::size_t) { calls.fetch_add(1); });
    EXPECT_EQ(calls.load(), 0u);
  }
}

TEST(ParallelTasks, ExceptionOnCallerThreadArrives) {
  try {
    run_parallel(10, 1, [](std::size_t i) {
      if (i == 5) throw std::runtime_error("task 5 failed");
    });
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error& e) {
    EXPECT_EQ(std::string(e.what()), "task 5 failed");
  }
}

TEST(ParallelTasks, ExceptionOnHelperThreadArrivesAndJoinsAll) {
  const std::thread::id caller_id = std::this_thread::get_id();
  std::mutex mutex;
  std::condition_variable cv;
  bool helper_claimed = false;
  bool helper_threw = false;
  std::atomic<int> active{0};
  std::atomic<int> completed{0};

  struct ActiveGuard {
    std::atomic<int>& active;
    std::atomic<int>& completed;
    ActiveGuard(std::atomic<int>& a, std::atomic<int>& c)
        : active(a), completed(c) {
      active.fetch_add(1);
    }
    ~ActiveGuard() {
      active.fetch_sub(1);
      completed.fetch_add(1);
    }
  };

  try {
    run_parallel(3, 3, [&](std::size_t) {
      ActiveGuard guard(active, completed);
      const bool is_helper = std::this_thread::get_id() != caller_id;
      std::unique_lock lock(mutex);
      if (is_helper && !helper_claimed) {
        helper_claimed = true;
        helper_threw = true;
        lock.unlock();
        cv.notify_all();
        throw std::runtime_error("helper thread failure");
      }
      cv.wait(lock, [&] { return helper_threw; });
    });
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error& e) {
    EXPECT_EQ(std::string(e.what()), "helper thread failure");
  }
  EXPECT_EQ(active.load(), 0);
  EXPECT_EQ(completed.load(), 3);
}

}  // namespace
}  // namespace forge::models::detail
