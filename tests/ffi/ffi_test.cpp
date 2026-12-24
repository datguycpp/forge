// ffi_test.cpp — C ABI regression tests for forge_ffi (ADR 0007 §3, §7b; R-2).
//
// Plain gtest against the C ABI, so the release ctest leg and the sanitizer
// leg cover the boundary without a Rust toolchain. The stub backend never
// dereferences a view's data pointer, so a test that claims a byte_len larger
// than any real allocation passes a stand-in non-null pointer.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>

#include "forge_ffi.h"

namespace {

// Deterministic allocation-failure injection: while set, every C++ allocation
// throws std::bad_alloc, so the OOM mapping is exercised without exhausting
// memory. Set only across a single FFI call; the test body does no allocating
// while it is set.
std::atomic<bool> g_fail_allocs{false};

}  // namespace

// Replacing the global allocation functions is the one hook that makes an
// allocation inside forge_ffi fail on demand. Every form is replaced so new and
// delete stay paired (malloc/free) under the sanitizers too.
void* operator new(std::size_t n) {
  if (g_fail_allocs.load()) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)));
}

TEST_F(FfiLoanTest, RankAndDtypeOutOfRangeAreRejected) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {2, 1};
  forge_view_t rank0 = view_of(data, shape, strides, 0, sizeof(data));
  ExpectRejected(rank0);
  forge_view_t rank9 = view_of(data, shape, strides, 9, sizeof(data));
  ExpectRejected(rank9);
  forge_view_t dtype = view_of(data, shape, strides, 2, sizeof(data));
  dtype.dtype_code = 7;
  ExpectRejected(dtype, "dtype");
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

TEST_F(FfiLoanTest, OutOfMemoryInLoanTakeLeavesPreviousLoanUntouched) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {2, 1};
  forge_view_t v = view_of(data, shape, strides, 2, sizeof(data));
  forge_loan_t* loan = nullptr;

  g_fail_allocs = true;
  forge_status st = forge_loan_take(session_, &v, &loan);
  g_fail_allocs = false;

  EXPECT_EQ(st, FORGE_OOM);
  EXPECT_EQ(loan, nullptr);
  EXPECT_TRUE(message_contains("out of memory"));
  // The failed take must not have bumped the generation.
  ExpectPreviousLoanConsumable();
}

TEST_F(FfiLoanTest, ErrorReportingItselfDoesNotAllocate) {
  // Consuming the same loan twice takes the stale-loan path, which formats an
  // error message. It must report STALE_LOAN even while allocation is failing,
  // not turn into an OOM of its own.
  ASSERT_EQ(forge_loan_consume(good_), FORGE_OK);
  g_fail_allocs = true;
  forge_status st = forge_loan_consume(good_);
  g_fail_allocs = false;
  EXPECT_EQ(st, FORGE_STALE_LOAN);
  EXPECT_TRUE(message_contains("already consumed"));
}

}  // namespace
