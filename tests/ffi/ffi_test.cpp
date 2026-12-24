// ffi_test.cpp — C ABI regression tests for forge_ffi (ADR 0007 §3, §7b; R-2).
//
// Plain gtest against the C ABI, so the release ctest leg and the sanitizer
// leg cover the boundary without a Rust toolchain. The stub backend never
// dereferences a view's data pointer, so a test that claims a byte_len larger
// than any real allocation passes a stand-in non-null pointer.
#include <gtest/gtest.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "forge_ffi.h"

namespace {

// Allocation-failure injection. g_allocs_until_failure = k lets the next k
// allocations succeed and makes the (k+1)-th fail (throw for the throwing
// forms, return nullptr for the nothrow forms); -1 (the default) disables
// injection. g_alloc_calls counts every allocation made through the replaced
// functions below. Tests are single-threaded.
std::atomic<long> g_allocs_until_failure{-1};
std::atomic<long> g_alloc_calls{0};

// Every allocation form funnels through here, so the counter and the injected
// failure see all of them. Alignments up to alignof(max_align_t) use malloc;
// larger ones use posix_memalign, which free() releases.
void* allocate(std::size_t n, std::size_t align) {
  g_alloc_calls.fetch_add(1);
  const long budget = g_allocs_until_failure.load();
  if (budget == 0) {
    g_allocs_until_failure.store(-1);  // one injected failure, then normal
    return nullptr;
  }
  if (budget > 0) g_allocs_until_failure.store(budget - 1);
  if (n == 0) n = 1;
  if (align <= alignof(std::max_align_t)) return std::malloc(n);
  void* p = nullptr;
  return posix_memalign(&p, align, n) == 0 ? p : nullptr;
}

void* allocate_or_throw(std::size_t n, std::size_t align) {
  if (void* p = allocate(n, align)) return p;
  throw std::bad_alloc();
}

}  // namespace

// The complete set of global allocation and deallocation functions (C++20:
// plain, array, nothrow, aligned, aligned-nothrow, sized, and sized aligned).
// Replacing only some of them mismatches allocators under ASan: libstdc++'s
// std::stable_sort allocates through the nothrow operator new, and a free()
// behind the unsized operator delete then reports alloc-dealloc-mismatch. Each
// allocation and release below is therefore one matched pair on malloc/free or
// posix_memalign/free.
void* operator new(std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new[](std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  return allocate(n, 0);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return allocate(n, 0);
}
void* operator new(std::size_t n, std::align_val_t a) {
  return allocate_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return allocate_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new(std::size_t n, std::align_val_t a,
                   const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a,
                     const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a));
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(p);
}

namespace {

// A rank-N F32 view. The shape/stride arrays are owned by the caller and must
// outlive the call.
forge_view_t view_of(float* data, const int64_t* shape, const int64_t* strides,
                     uint32_t rank, uint64_t byte_len) {
  forge_view_t v{};
  v.data = data;
  v.shape = shape;
  v.strides = strides;
  v.dtype_code = 1;  // F32
  v.rank = rank;
  v.byte_len = byte_len;
  return v;
}

bool message_contains(const char* needle) {
  return std::string(forge_last_error()).find(needle) != std::string::npos;
}

// Every test starts with one outstanding "previous" loan (a contiguous {2,2}
// view over 4 floats). Each rejection test must leave it consumable.
class FfiLoanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(forge_model_open(&model_), FORGE_OK);
    ASSERT_EQ(forge_session_create(model_, &session_), FORGE_OK);
    ASSERT_EQ(forge_loan_take(session_, &good_view_, &good_), FORGE_OK)
        << forge_last_error();
  }
  void TearDown() override {
    forge_session_free(session_);
    forge_model_free(model_);
  }

  // Passes when the rejected take did not invalidate the previous loan. The
  // consume is the check, so the loan is re-armed afterwards: a test that
  // makes several rejections in a row needs a live previous loan each time.
  void ExpectPreviousLoanConsumable() {
    EXPECT_EQ(forge_loan_consume(good_), FORGE_OK) << forge_last_error();
    EXPECT_EQ(forge_loan_take(session_, &good_view_, &good_), FORGE_OK)
        << forge_last_error();
  }

  // Asserts that `v` is rejected as INVALID_ARG, leaves no loan, and leaves
  // the previous loan consumable. If `reason` is given, last_error must name it
  // (checked before the consume, which clears the error on success).
  void ExpectRejected(const forge_view_t& v, const char* reason = nullptr) {
    forge_loan_t* loan = nullptr;
    EXPECT_EQ(forge_loan_take(session_, &v, &loan), FORGE_INVALID_ARG)
        << forge_last_error();
    EXPECT_EQ(loan, nullptr);
    if (reason != nullptr) {
      EXPECT_TRUE(message_contains(reason)) << forge_last_error();
    }
    ExpectPreviousLoanConsumable();
  }

  forge_model_t* model_ = nullptr;
  forge_session_t* session_ = nullptr;
  float good_data_[4] = {0, 0, 0, 0};
  int64_t good_shape_[2] = {2, 2};
  int64_t good_strides_[2] = {2, 1};
  forge_view_t good_view_ =
      view_of(good_data_, good_shape_, good_strides_, 2, sizeof(good_data_));
  forge_loan_t* good_ = nullptr;
};

// --- validation that already held before R-2 --------------------------------

TEST_F(FfiLoanTest, NewLoanInvalidatesPreviousLoan) {
  forge_loan_t* second = nullptr;
  ASSERT_EQ(forge_loan_take(session_, &good_view_, &second), FORGE_OK);
  EXPECT_EQ(forge_loan_consume(good_), FORGE_STALE_LOAN);
  EXPECT_TRUE(message_contains("stale loan"));
  EXPECT_EQ(forge_loan_consume(second), FORGE_OK);
}

TEST_F(FfiLoanTest, NegativeStrideIsRejected) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {-2, 1};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_loan_take: negative shape/stride");
}

TEST_F(FfiLoanTest, RankAndDtypeOutOfRangeAreRejected) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {2, 1};
  forge_view_t rank0 = view_of(data, shape, strides, 0, sizeof(data));
  ExpectRejected(rank0, "forge_loan_take: rank must be");
  forge_view_t rank9 = view_of(data, shape, strides, 9, sizeof(data));
  ExpectRejected(rank9, "forge_loan_take: rank must be");
  forge_view_t dtype = view_of(data, shape, strides, 2, sizeof(data));
  dtype.dtype_code = 7;
  ExpectRejected(dtype, "forge_loan_take: unsupported dtype");
}

TEST_F(FfiLoanTest, NullArgumentsAreInvalidArg) {
  forge_loan_t* loan = nullptr;
  EXPECT_EQ(forge_loan_take(nullptr, &good_view_, &loan), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_loan_take(session_, nullptr, &loan), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_loan_take(session_, &good_view_, nullptr), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_loan_consume(nullptr), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_session_step(nullptr), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_session_free(nullptr), FORGE_INVALID_ARG);
  EXPECT_EQ(forge_model_free(nullptr), FORGE_INVALID_ARG);
  ExpectPreviousLoanConsumable();
}

// --- no C++ exception crosses the boundary (ADR 0007 §3) --------------------

// A fresh model and session holding `takes` live loans over a 2x2 view; the
// newest is returned in *prev. Each sweep step builds its own, so every step
// starts from the same allocator state.
class SessionWithLoans {
 public:
  SessionWithLoans(int takes, forge_loan_t** prev) {
    EXPECT_EQ(forge_model_open(&model_), FORGE_OK);
    EXPECT_EQ(forge_session_create(model_, &session_), FORGE_OK);
    for (int i = 0; i < takes; ++i) {
      EXPECT_EQ(Take(prev), FORGE_OK) << forge_last_error();
    }
  }
  ~SessionWithLoans() {
    forge_session_free(session_);
    forge_model_free(model_);
  }
  SessionWithLoans(const SessionWithLoans&) = delete;
  SessionWithLoans& operator=(const SessionWithLoans&) = delete;

  forge_status Take(forge_loan_t** out) {
    return forge_loan_take(session_, &view_, out);
  }

 private:
  forge_model_t* model_ = nullptr;
  forge_session_t* session_ = nullptr;
  float data_[4] = {};
  int64_t shape_[2] = {2, 2};
  int64_t strides_[2] = {2, 1};
  forge_view_t view_ = view_of(data_, shape_, strides_, 2, sizeof(data_));
};

// Allocations made by one uninjected take on a session holding `takes_before`
// live loans.
long CountAllocationsOfTake(int takes_before) {
  forge_loan_t* prev = nullptr;
  SessionWithLoans s(takes_before, &prev);
  forge_loan_t* out = nullptr;
  g_alloc_calls = 0;
  EXPECT_EQ(s.Take(&out), FORGE_OK) << forge_last_error();
  return g_alloc_calls.load();
}

// Fails the (n+1)-th allocation of a take for n = 0, 1, ... until a take
// succeeds. `total` is the take's allocation count; the first success must come
// at n == total, so every allocation point has been failed once. Each failing
// step must report FORGE_OOM, leave *out untouched and leave the previous loan
// consumable.
void SweepAllocationFailures(int takes_before, long total) {
  for (long n = 0;; ++n) {
    ASSERT_LE(n, total) << "takes never succeeded";
    forge_loan_t* prev = nullptr;
    SessionWithLoans s(takes_before, &prev);
    forge_loan_t* out = nullptr;
    g_allocs_until_failure = n;
    const forge_status st = s.Take(&out);
    g_allocs_until_failure = -1;
    if (st == FORGE_OK) {
      EXPECT_EQ(n, total)
          << "take succeeded before every allocation was failed";
      return;
    }
    EXPECT_EQ(st, FORGE_OOM) << "failing allocation " << n << " of " << total;
    EXPECT_EQ(out, nullptr) << "failing allocation " << n;
    EXPECT_TRUE(message_contains("out of memory")) << forge_last_error();
    EXPECT_EQ(forge_loan_consume(prev), FORGE_OK)
        << "previous loan after failing allocation " << n << ": "
        << forge_last_error();
  }
}

TEST(FfiLoanAllocationSweep,
     FailureAtEveryAllocationLeavesPreviousLoanUntouched) {
  // One loan already live: the record vector has room, so no growth.
  SweepAllocationFailures(1, CountAllocationsOfTake(1));
}

TEST(FfiLoanAllocationSweep, FailureWhileGrowingTheRecordVectorIsRecoverable) {
  // Four live loans fill the record vector's first capacity, so the fifth take
  // must reallocate it. The growth is checked by measurement, not assumed: it
  // shows as extra allocations in the same take.
  const long plain = CountAllocationsOfTake(1);
  const long growing = CountAllocationsOfTake(4);
  EXPECT_GT(growing, plain) << "the fifth loan did not reallocate the vector";
  SweepAllocationFailures(4, growing);
}

// The replaced allocator must serve every path a test can reach, not only the
// ordinary new that forge_ffi uses: nothrow and aligned new/delete, and
// std::stable_sort, whose temporary buffer libstdc++ takes from the nothrow
// operator new. A missing pair here is the alloc-dealloc-mismatch that ASan
// reported on Linux. Injection also applies to the nothrow forms, which report
// failure by returning nullptr.
TEST(FfiAllocatorHook, NothrowAlignedAndStableSortRoundTrip) {
  void* p = ::operator new(64, std::nothrow);
  ASSERT_NE(p, nullptr);
  ::operator delete(p, std::nothrow);
  void* q = ::operator new[](16, std::nothrow);
  ASSERT_NE(q, nullptr);
  ::operator delete[](q, std::nothrow);
  void* a = ::operator new(64, std::align_val_t{64});
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % 64, 0u);
  ::operator delete(a, std::align_val_t{64});

  std::vector<int> small{5, 3, 4, 1, 2};
  std::stable_sort(small.begin(), small.end());
  EXPECT_TRUE(std::is_sorted(small.begin(), small.end()));

  // Large enough that stable_sort uses its temporary buffer. Keys repeat and
  // the second element records insertion order, so sorting by the first element
  // and checking pair order also checks stability.
  std::vector<std::pair<int, int>> big;
  for (int i = 0; i < 4096; ++i) big.emplace_back((i * 7919) % 64, i);
  std::stable_sort(big.begin(), big.end(), [](const auto& x, const auto& y) {
    return x.first < y.first;
  });
  EXPECT_TRUE(std::is_sorted(big.begin(), big.end()));

  g_allocs_until_failure = 0;
  void* injected = ::operator new(8, std::nothrow);
  g_allocs_until_failure = -1;
  EXPECT_EQ(injected, nullptr);
}

TEST_F(FfiLoanTest, ErrorReportingItselfDoesNotAllocate) {
  // Consuming the same loan twice takes the stale-loan path, which formats an
  // error message. It must report STALE_LOAN even while allocation is failing,
  // not turn into an OOM of its own. The first allocation is failed.
  ASSERT_EQ(forge_loan_consume(good_), FORGE_OK);
  g_allocs_until_failure = 0;
  forge_status st = forge_loan_consume(good_);
  g_allocs_until_failure = -1;
  EXPECT_EQ(st, FORGE_STALE_LOAN);
  EXPECT_TRUE(message_contains("already consumed"));
}

// --- view bounds: required_elements(shape, strides) <= byte_len / 4 ---------

TEST_F(FfiLoanTest, StridedViewOutOfBoundsIsRejected) {
  // Row stride 100 reaches element 101 of a 4-element (16-byte) buffer.
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {100, 1};
  forge_view_t v = view_of(data, shape, strides, 2, 16);
  ExpectRejected(v, "forge_loan_take: view requires");
}

TEST_F(FfiLoanTest, StridedViewThatExactlyFitsIsAccepted) {
  // Last element is at offset 1*3 + 1*1 = 4, so 5 elements (20 bytes) are
  // needed.
  float data[5] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  forge_view_t v = view_of(data, shape, strides, 2, 20);
  forge_loan_t* loan = nullptr;
  ASSERT_EQ(forge_loan_take(session_, &v, &loan), FORGE_OK)
      << forge_last_error();
  EXPECT_EQ(forge_loan_consume(loan), FORGE_OK);
  // The accepted take superseded the previous loan.
  EXPECT_EQ(forge_loan_consume(good_), FORGE_STALE_LOAN);
}

TEST_F(FfiLoanTest, OneElementShortOfFittingIsRejected) {
  float data[4] = {};  // 16 bytes = 4 elements; the view needs 5
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  ExpectRejected(view_of(data, shape, strides, 2, 16),
                 "forge_loan_take: view requires");
}

TEST_F(FfiLoanTest, OneByteShortOfFittingIsRejected) {
  // 19 bytes holds only floor(19 / 4) = 4 whole elements; the view needs 5.
  float data[5] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  ExpectRejected(view_of(data, shape, strides, 2, 19),
                 "forge_loan_take: view requires");
}

TEST_F(FfiLoanTest, ElementCountOverflowIsRejected) {
  // 2^32 * 2^32 elements does not fit in int64: the count itself overflows.
  float data[1] = {};
  int64_t shape[2] = {int64_t{1} << 32, int64_t{1} << 32};
  int64_t strides[2] = {1, 1};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_loan_take: shape: element count overflows");
}

TEST_F(FfiLoanTest, StridedSpanOverflowIsRejected) {
  // 2^31 * 2^31 elements fit in int64, but the strided span
  // 1 + (2^31-1)*2^32 + (2^31-1)*2^32 does not.
  float data[1] = {};
  int64_t shape[2] = {int64_t{1} << 31, int64_t{1} << 31};
  int64_t strides[2] = {int64_t{1} << 32, int64_t{1} << 32};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_loan_take: shape: strided span overflows");
}

TEST_F(FfiLoanTest, ZeroSizeViewFitsAnyByteLen) {
  // The element count does not overflow and a dimension is zero, so the view
  // addresses no elements and byte_len 0 is enough (see
  // ZeroSizeDimensionFollowsDimensionOrderForOverflow for the overflow case).
  float data[1] = {};
  int64_t shape[2] = {0, 5};
  int64_t strides[2] = {5, 1};
  forge_view_t v = view_of(data, shape, strides, 2, 0);
  forge_loan_t* loan = nullptr;
  ASSERT_EQ(forge_loan_take(session_, &v, &loan), FORGE_OK)
      << forge_last_error();
  EXPECT_EQ(forge_loan_consume(loan), FORGE_OK);
}

TEST_F(FfiLoanTest, ZeroSizeViewWithNullDataIsRejected) {
  // Documented rule (forge_ffi.h): data, shape and strides are always non-null,
  // even when the view holds no elements.
  int64_t shape[2] = {0, 5};
  int64_t strides[2] = {5, 1};
  ExpectRejected(view_of(nullptr, shape, strides, 2, 0),
                 "forge_loan_take: view pointers must be non-null");
}

TEST_F(FfiLoanTest, ZeroSizeDimensionFollowsDimensionOrderForOverflow) {
  // The element count is multiplied in dimension order (shape.hpp numel). A
  // zero dimension resets the running product to 0, so an overflow that comes
  // before the first zero rejects the view, while one after it is never
  // reached.
  float data[1] = {};
  int64_t strides[3] = {1, 1, 1};
  int64_t overflow_first[3] = {INT64_MAX, 2, 0};
  ExpectRejected(view_of(data, overflow_first, strides, 3, 0),
                 "forge_loan_take: shape: element count overflows");
  int64_t zero_first[3] = {INT64_MAX, 0, 2};
  forge_view_t v = view_of(data, zero_first, strides, 3, 0);
  forge_loan_t* loan = nullptr;
  ASSERT_EQ(forge_loan_take(session_, &v, &loan), FORGE_OK)
      << forge_last_error();
  EXPECT_EQ(forge_loan_consume(loan), FORGE_OK);
}

// Guard, not a regression test: the original code already divided byte_len
// before converting it, so this passes on the original too. It pins the
// unsigned comparison the new check depends on. A signed conversion of byte_len
// before the division would make 2^63+3 negative. data is a stand-in pointer;
// the stub never reads it.
TEST_F(FfiLoanTest, GuardByteLenAboveInt64MaxStaysUnsigned) {
  // byte_len = 2^63 + 3 holds floor((2^63+3)/4) = 2^61 elements.
  const uint64_t kByteLen = (uint64_t{1} << 63) + 3;
  float data[1] = {};
  int64_t strides[1] = {1};
  int64_t too_big_shape[1] = {(int64_t{1} << 61) + 1};
  ExpectRejected(view_of(data, too_big_shape, strides, 1, kByteLen),
                 "forge_loan_take: view requires");

  // Last: an accepted take supersedes the previous loan, so it is checked last.
  int64_t fits_shape[1] = {int64_t{1} << 61};
  forge_view_t fits = view_of(data, fits_shape, strides, 1, kByteLen);
  forge_loan_t* loan = nullptr;
  ASSERT_EQ(forge_loan_take(session_, &fits, &loan), FORGE_OK)
      << forge_last_error();
  EXPECT_EQ(forge_loan_consume(loan), FORGE_OK);
}

}  // namespace
