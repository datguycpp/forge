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
  // A zero-size dimension addresses no elements, so it fits even byte_len 0.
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

TEST_F(FfiLoanTest, ByteLenAboveInt64MaxIsTreatedAsUnsigned) {
  // byte_len = 2^63 + 3 is above INT64_MAX. Read as unsigned it holds
  // floor((2^63+3)/4) = 2^61 elements; a signed reading would be negative and
  // reject everything. data is a stand-in pointer: the stub never reads it.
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
