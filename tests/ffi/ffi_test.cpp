// ffi_test.cpp — C ABI tests for forge_ffi (ADR 0007, ADR 0017), on the tiny
// models of tests/data/tiny_model.
//
// Plain gtest against the C ABI, so the release, sanitizer and ThreadSanitizer
// ctest legs cover the boundary without a Rust toolchain.
#include <gtest/gtest.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <forge/accelerators/metal.hpp>
#include <forge/formats/json.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/generation_defaults.hpp>
#include <forge/sampling.hpp>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "forge_ffi.h"

namespace {

// Allocation-failure injection. g_allocs_until_failure = k lets the next k
// allocations succeed and makes the (k+1)-th fail (throw for the throwing
// forms, return nullptr for the nothrow forms); -1 (the default) disables
// injection. g_alloc_calls counts every allocation made through the replaced
// functions below. Loading a model allocates on the calling thread and starts
// helper threads, hence the atomics.
std::atomic<long> g_allocs_until_failure{-1};
std::atomic<long> g_alloc_calls{0};

// Every allocation form funnels through here, so the counter and the injected
// failure see all of them. Alignments up to alignof(max_align_t) use malloc;
// larger ones use posix_memalign, which free() releases.
void* allocate(std::size_t n, std::size_t align) {
  g_alloc_calls.fetch_add(1);
  long budget = g_allocs_until_failure.load();
  while (budget >= 0 &&
         !g_allocs_until_failure.compare_exchange_weak(budget, budget - 1)) {
  }
  if (budget == 0) return nullptr;  // one injected failure, then normal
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

namespace fs = std::filesystem;
namespace models = forge::models;
namespace sampling = forge::sampling;

const std::string kTied = std::string(FORGE_TINY_MODEL_DIR) + "/tied";
const std::string kUntied = std::string(FORGE_TINY_MODEL_DIR) + "/untied";

// --- helpers -----------------------------------------------------------------

bool message_contains(const char* needle) {
  return std::string(forge_last_error()).find(needle) != std::string::npos;
}

forge_sampling_t neutral(std::uint64_t seed = 0) {
  return forge_sampling_t{1.0f, 0, 1.0f, 1.0f, 0, 0, seed};
}

forge_sampling_t greedy() {
  forge_sampling_t s = neutral();
  s.greedy = 1;
  return s;
}

// Draws that depend on the random numbers and on every id in the history.
forge_sampling_t penalised(std::uint64_t seed = 7) {
  forge_sampling_t s = neutral(seed);
  s.repetition_penalty = 50.0f;
  return s;
}

forge_session_options_t options(std::int64_t capacity,
                                std::int64_t max_chunk = 0,
                                forge_sampling_t s = greedy()) {
  return forge_session_options_t{capacity, max_chunk, s};
}

std::vector<std::int32_t> some_ids(std::size_t n, std::int32_t vocab) {
  std::vector<std::int32_t> ids(n);
  for (std::size_t i = 0; i < n; ++i) {
    ids[i] = static_cast<std::int32_t>((i * 37 + 5) %
                                       static_cast<std::size_t>(vocab));
  }
  return ids;
}

struct Model {
  explicit Model(const std::string& dir = kUntied,
                 std::uint32_t backend = FORGE_BACKEND_CPU,
                 std::uint32_t weights = FORGE_WEIGHTS_AUTO) {
    EXPECT_EQ(forge_model_load(dir.c_str(), backend, weights, &handle),
              FORGE_OK)
        << forge_last_error();
    if (handle != nullptr) {
      EXPECT_EQ(forge_model_info(handle, &info), FORGE_OK);
    }
  }
  ~Model() { release(); }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  void release() {
    if (handle != nullptr) EXPECT_EQ(forge_model_free(handle), FORGE_OK);
    handle = nullptr;
  }
  std::int32_t vocab() const {
    return static_cast<std::int32_t>(info.vocab_size);
  }
  forge_model_t* handle = nullptr;
  forge_model_info_t info{};
};

struct Session {
  Session(const Model& model, const forge_session_options_t& o) {
    EXPECT_EQ(forge_session_create(model.handle, &o, &handle), FORGE_OK)
        << forge_last_error();
  }
  ~Session() {
    if (handle != nullptr) EXPECT_EQ(forge_session_free(handle), FORGE_OK);
  }
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  forge_status prefill(const std::vector<std::int32_t>& ids,
                       const forge_cancel_t* cancel = nullptr) {
    return forge_session_prefill(handle, ids.data(), ids.size(), cancel);
  }
  std::int64_t length() const {
    std::int64_t n = -1;
    EXPECT_EQ(forge_session_length(handle, &n), FORGE_OK);
    return n;
  }
  // The logits as bits; the loan taken for it is given back.
  std::vector<std::uint32_t> bits() {
    forge_loan_t loan{};
    forge_view_t view{};
    EXPECT_EQ(forge_session_logits(handle, &loan, &view), FORGE_OK)
        << forge_last_error();
    if (view.data == nullptr) return {};
    std::vector<std::uint32_t> out(static_cast<std::size_t>(view.shape[0]));
    std::memcpy(out.data(), view.data, out.size() * 4);
    EXPECT_EQ(forge_loan_consume(handle, loan), FORGE_OK);
    return out;
  }
  std::int32_t sample() {
    forge_loan_t loan{};
    forge_view_t view{};
    std::int32_t id = -1;
    EXPECT_EQ(forge_session_logits(handle, &loan, &view), FORGE_OK)
        << forge_last_error();
    EXPECT_EQ(forge_session_sample(handle, loan, &id), FORGE_OK)
        << forge_last_error();
    return id;
  }
  // Draws from the same logits again and again: depends on the random numbers
  // and, with a repetition penalty, on the ids the session holds.
  std::vector<std::int32_t> draws(int n = 16) {
    std::vector<std::int32_t> out;
    for (int i = 0; i < n; ++i) out.push_back(sample());
    return out;
  }
  // `steps` tokens of sample and decode after a prefill.
  std::vector<std::int32_t> generate(int steps) {
    std::vector<std::int32_t> out;
    for (int i = 0; i < steps; ++i) {
      const std::int32_t id = sample();
      out.push_back(id);
      EXPECT_EQ(forge_session_decode(handle, id, nullptr), FORGE_OK)
          << forge_last_error();
    }
    return out;
  }
  forge_session_t* handle = nullptr;
};

struct Cancel {
  Cancel() { EXPECT_EQ(forge_cancel_create(&handle), FORGE_OK); }
  ~Cancel() { EXPECT_EQ(forge_cancel_free(handle), FORGE_OK); }
  Cancel(const Cancel&) = delete;
  Cancel& operator=(const Cancel&) = delete;
  void set(bool on) {
    EXPECT_EQ(forge_cancel_set(handle, on ? 1 : 0), FORGE_OK);
  }
  forge_cancel_t* handle = nullptr;
};

// A copy of a tiny model directory that a test may damage.
struct ScratchModel {
  explicit ScratchModel(const std::string& from) {
    static std::atomic<int> counter{0};
    dir = fs::temp_directory_path() /
          ("forge-ffi-test-" + std::to_string(::getpid()) + "-" +
           std::to_string(counter.fetch_add(1)));
    fs::create_directories(dir);
    for (const char* name :
         {"config.json", "generation_config.json", "model.safetensors"}) {
      fs::copy_file(fs::path(from) / name, dir / name,
                    fs::copy_options::overwrite_existing);
    }
  }
  ~ScratchModel() {
    std::error_code ignored;
    fs::remove_all(dir, ignored);
  }
  void write(const char* name, const std::string& text) const {
    std::ofstream(dir / name, std::ios::binary | std::ios::trunc) << text;
  }
  std::string read(const char* name) const {
    std::ifstream in(dir / name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
  }
  fs::path dir;
};

// A rank-N F32 view. The shape/stride arrays are owned by the caller and must
// outlive the call.
forge_view_t view_of(const float* data, const int64_t* shape,
                     const int64_t* strides, uint32_t rank, uint64_t byte_len) {
  forge_view_t v{};
  v.data = data;
  v.shape = shape;
  v.strides = strides;
  v.dtype_code = 1;  // F32
  v.rank = rank;
  v.byte_len = byte_len;
  return v;
}

// Every test starts with a session that has logits and one outstanding
// "previous" loan on them.
class FfiLoanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(session_.prefill({1, 2, 3}), FORGE_OK) << forge_last_error();
    TakePrevious();
  }

  void TakePrevious() {
    ASSERT_EQ(forge_session_logits(session_.handle, &good_, &good_view_),
              FORGE_OK)
        << forge_last_error();
  }

  forge_status Consume(forge_loan_t loan) {
    return forge_loan_consume(session_.handle, loan);
  }

  // The consume is the check, so the loan is re-armed afterwards: a test that
  // makes several rejections in a row needs a live previous loan each time.
  void ExpectPreviousLoanConsumable() {
    EXPECT_EQ(Consume(good_), FORGE_OK) << forge_last_error();
    TakePrevious();
  }

  // Asserts that `v` is rejected as INVALID_ARG and leaves the previous loan
  // consumable. If `reason` is given, last_error must name it (checked before
  // the consume, which clears the error on success).
  void ExpectRejected(const forge_view_t& v, const char* reason = nullptr) {
    EXPECT_EQ(forge_view_check(&v), FORGE_INVALID_ARG) << forge_last_error();
    if (reason != nullptr) {
      EXPECT_TRUE(message_contains(reason)) << forge_last_error();
    }
    ExpectPreviousLoanConsumable();
  }

  Model model_;
  Session session_{model_, options(16)};
  forge_loan_t good_{};
  forge_view_t good_view_{};
};

// --- loans -------------------------------------------------------------------

TEST_F(FfiLoanTest, NewLoanInvalidatesPreviousLoan) {
  const forge_loan_t first = good_;
  TakePrevious();
  EXPECT_EQ(Consume(first), FORGE_STALE_LOAN);
  EXPECT_TRUE(message_contains("stale loan"));
  EXPECT_EQ(Consume(good_), FORGE_OK);
}

TEST_F(FfiLoanTest, TheViewDescribesTheLogits) {
  EXPECT_EQ(good_view_.rank, 1u);
  EXPECT_EQ(good_view_.shape[0], model_.info.vocab_size);
  EXPECT_EQ(good_view_.strides[0], 1);
  EXPECT_EQ(good_view_.byte_len,
            static_cast<std::uint64_t>(model_.info.vocab_size) * 4);
  EXPECT_EQ(forge_view_check(&good_view_), FORGE_OK) << forge_last_error();
}

TEST_F(FfiLoanTest, EveryKindOfStaleLoanIsRefused) {
  const auto expect_stale = [&](forge_loan_t loan) {
    std::int32_t id = -7;
    EXPECT_EQ(forge_session_sample(session_.handle, loan, &id),
              FORGE_STALE_LOAN);
    EXPECT_EQ(id, -7);
    EXPECT_EQ(Consume(loan), FORGE_STALE_LOAN);
    EXPECT_TRUE(message_contains("stale loan")) << forge_last_error();
    EXPECT_TRUE(message_contains("generation")) << forge_last_error();
  };

  // Never issued: zero, a made-up generation, a made-up session.
  expect_stale({0, 0});
  expect_stale({good_.session_id, 0});
  expect_stale({good_.session_id, good_.generation + 1});
  expect_stale({good_.session_id + 1000, good_.generation});
  // Another session's, whose generation is the same number.
  Session other(model_, options(16));
  ASSERT_EQ(other.prefill({1, 2, 3}), FORGE_OK);
  forge_loan_t theirs{};
  forge_view_t view{};
  ASSERT_EQ(forge_session_logits(other.handle, &theirs, &view), FORGE_OK);
  EXPECT_EQ(theirs.generation, good_.generation);
  EXPECT_NE(theirs.session_id, good_.session_id);
  expect_stale(theirs);
  EXPECT_TRUE(message_contains("not from this session"));
  EXPECT_EQ(forge_loan_consume(other.handle, theirs), FORGE_OK);
  // None of that touched the live loan.
  ExpectPreviousLoanConsumable();

  // Consumed, by consume and by sample.
  ASSERT_EQ(Consume(good_), FORGE_OK);
  expect_stale(good_);
  EXPECT_TRUE(message_contains("already consumed"));
  TakePrevious();
  std::int32_t id = -1;
  ASSERT_EQ(forge_session_sample(session_.handle, good_, &id), FORGE_OK);
  expect_stale(good_);
  EXPECT_TRUE(message_contains("already consumed"));

  // Replaced.
  TakePrevious();
  forge_loan_t old = good_;
  TakePrevious();
  expect_stale(old);
  ExpectPreviousLoanConsumable();

  // Ended by decode.
  old = good_;
  ASSERT_EQ(forge_session_decode(session_.handle, 4, nullptr), FORGE_OK);
  expect_stale(old);
  // By prefill.
  TakePrevious();
  old = good_;
  ASSERT_EQ(session_.prefill({5}), FORGE_OK);
  expect_stale(old);
  // By truncate, also to the current length, which takes the logits too.
  TakePrevious();
  old = good_;
  ASSERT_EQ(forge_session_truncate(session_.handle, session_.length()),
            FORGE_OK);
  expect_stale(old);
  forge_loan_t none{};
  forge_view_t empty{};
  EXPECT_EQ(forge_session_logits(session_.handle, &none, &empty),
            FORGE_INVALID_ARG);
  EXPECT_TRUE(message_contains("no logits"));
  EXPECT_EQ(none.generation, 0u);
  EXPECT_EQ(empty.data, nullptr);
}

TEST_F(FfiLoanTest, SetSamplingKeepsTheLoan) {
  const forge_sampling_t s = neutral(3);
  ASSERT_EQ(forge_session_set_sampling(session_.handle, &s), FORGE_OK);
  EXPECT_EQ(Consume(good_), FORGE_OK) << forge_last_error();
}

TEST_F(FfiLoanTest, NullArgumentsAreInvalidArg) {
  forge_session_t* const s = session_.handle;
  forge_model_t* const m = model_.handle;
  const forge_session_options_t o = options(8);
  const forge_sampling_t params = neutral();
  forge_model_t* model = nullptr;
  forge_session_t* session = nullptr;
  forge_model_info_t info{};
  forge_loan_t loan{};
  forge_view_t view{};
  std::uint64_t bytes = 0;
  std::int64_t length = -1;
  std::int32_t id = -1;
  const std::int32_t ids[1] = {1};

  const forge_status statuses[] = {
      forge_view_check(nullptr),
      forge_model_load(nullptr, FORGE_BACKEND_CPU, FORGE_WEIGHTS_AUTO, &model),
      forge_model_load(kTied.c_str(), FORGE_BACKEND_CPU, FORGE_WEIGHTS_AUTO,
                       nullptr),
      forge_model_info(nullptr, &info),
      forge_model_info(m, nullptr),
      forge_model_free(nullptr),
      forge_session_bytes(nullptr, &o, &bytes),
      forge_session_bytes(m, nullptr, &bytes),
      forge_session_bytes(m, &o, nullptr),
      forge_session_create(nullptr, &o, &session),
      forge_session_create(m, nullptr, &session),
      forge_session_create(m, &o, nullptr),
      forge_session_free(nullptr),
      forge_session_stats(nullptr, nullptr),
      forge_session_length(nullptr, &length),
      forge_session_length(s, nullptr),
      forge_session_truncate(nullptr, 0),
      forge_session_set_sampling(nullptr, &params),
      forge_session_set_sampling(s, nullptr),
      forge_session_prefill(nullptr, ids, 1, nullptr),
      forge_session_prefill(s, nullptr, 1, nullptr),
      forge_session_decode(nullptr, 1, nullptr),
      forge_session_logits(nullptr, &loan, &view),
      forge_session_logits(s, nullptr, &view),
      forge_session_logits(s, &loan, nullptr),
      forge_loan_consume(nullptr, good_),
      forge_session_sample(nullptr, good_, &id),
      forge_session_sample(s, good_, nullptr),
      forge_cancel_create(nullptr),
      forge_cancel_set(nullptr, 1),
      forge_cancel_free(nullptr),
  };
  for (std::size_t i = 0; i < std::size(statuses); ++i) {
    EXPECT_EQ(statuses[i], FORGE_INVALID_ARG) << "call " << i;
  }
  EXPECT_EQ(model, nullptr);
  EXPECT_EQ(session, nullptr);
  EXPECT_EQ(bytes, 0u);
  EXPECT_EQ(length, -1);
  EXPECT_EQ(id, -1);
  EXPECT_EQ(loan.generation, 0u);
  EXPECT_EQ(session_.length(), 3);
  EXPECT_STREQ(forge_last_error(), "");  // cleared by the successful call
  ExpectPreviousLoanConsumable();
}

TEST_F(FfiLoanTest, ErrorReportingItselfDoesNotAllocate) {
  // Consuming the same loan twice takes the stale-loan path, which formats an
  // error message. It must report STALE_LOAN even while allocation is failing,
  // not turn into an OOM of its own. The first allocation is failed.
  ASSERT_EQ(Consume(good_), FORGE_OK);
  g_allocs_until_failure = 0;
  const forge_status st = Consume(good_);
  g_allocs_until_failure = -1;
  EXPECT_EQ(st, FORGE_STALE_LOAN);
  EXPECT_TRUE(message_contains("already consumed"));
}

// --- view bounds: required_elements(shape, strides) <= byte_len / 4 ---------

TEST_F(FfiLoanTest, NegativeStrideIsRejected) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {-2, 1};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_view_check: negative shape/stride");
}

TEST_F(FfiLoanTest, RankAndDtypeOutOfRangeAreRejected) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {2, 1};
  forge_view_t rank0 = view_of(data, shape, strides, 0, sizeof(data));
  ExpectRejected(rank0, "forge_view_check: rank must be");
  forge_view_t rank9 = view_of(data, shape, strides, 9, sizeof(data));
  ExpectRejected(rank9, "forge_view_check: rank must be");
  forge_view_t dtype = view_of(data, shape, strides, 2, sizeof(data));
  dtype.dtype_code = 7;
  ExpectRejected(dtype, "forge_view_check: unsupported dtype");
}

TEST_F(FfiLoanTest, StridedViewOutOfBoundsIsRejected) {
  // Row stride 100 reaches element 101 of a 4-element (16-byte) buffer.
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {100, 1};
  ExpectRejected(view_of(data, shape, strides, 2, 16),
                 "forge_view_check: view requires");
}

TEST_F(FfiLoanTest, StridedViewThatExactlyFitsIsAccepted) {
  // Last element is at offset 1*3 + 1*1 = 4, so 5 elements (20 bytes) are
  // needed.
  float data[5] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  const forge_view_t v = view_of(data, shape, strides, 2, 20);
  EXPECT_EQ(forge_view_check(&v), FORGE_OK) << forge_last_error();
}

TEST_F(FfiLoanTest, OneElementShortOfFittingIsRejected) {
  float data[4] = {};  // 16 bytes = 4 elements; the view needs 5
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  ExpectRejected(view_of(data, shape, strides, 2, 16),
                 "forge_view_check: view requires");
}

TEST_F(FfiLoanTest, OneByteShortOfFittingIsRejected) {
  // 19 bytes holds only floor(19 / 4) = 4 whole elements; the view needs 5.
  float data[5] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {3, 1};
  ExpectRejected(view_of(data, shape, strides, 2, 19),
                 "forge_view_check: view requires");
}

TEST_F(FfiLoanTest, ElementCountOverflowIsRejected) {
  // 2^32 * 2^32 elements does not fit in int64: the count itself overflows.
  float data[1] = {};
  int64_t shape[2] = {int64_t{1} << 32, int64_t{1} << 32};
  int64_t strides[2] = {1, 1};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_view_check: shape: element count overflows");
}

TEST_F(FfiLoanTest, StridedSpanOverflowIsRejected) {
  // 2^31 * 2^31 elements fit in int64, but the strided span
  // 1 + (2^31-1)*2^32 + (2^31-1)*2^32 does not.
  float data[1] = {};
  int64_t shape[2] = {int64_t{1} << 31, int64_t{1} << 31};
  int64_t strides[2] = {int64_t{1} << 32, int64_t{1} << 32};
  ExpectRejected(view_of(data, shape, strides, 2, sizeof(data)),
                 "forge_view_check: shape: strided span overflows");
}

TEST_F(FfiLoanTest, ZeroSizeViewFitsAnyByteLen) {
  // The element count does not overflow and a dimension is zero, so the view
  // addresses no elements and byte_len 0 is enough (see
  // ZeroSizeDimensionFollowsDimensionOrderForOverflow for the overflow case).
  float data[1] = {};
  int64_t shape[2] = {0, 5};
  int64_t strides[2] = {5, 1};
  const forge_view_t v = view_of(data, shape, strides, 2, 0);
  EXPECT_EQ(forge_view_check(&v), FORGE_OK) << forge_last_error();
}

TEST_F(FfiLoanTest, ZeroSizeViewWithNullDataIsRejected) {
  // Documented rule (forge_ffi.h): data, shape and strides are always non-null,
  // even when the view holds no elements.
  int64_t shape[2] = {0, 5};
  int64_t strides[2] = {5, 1};
  ExpectRejected(view_of(nullptr, shape, strides, 2, 0),
                 "forge_view_check: view pointers must be non-null");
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
                 "forge_view_check: shape: element count overflows");
  int64_t zero_first[3] = {INT64_MAX, 0, 2};
  const forge_view_t v = view_of(data, zero_first, strides, 3, 0);
  EXPECT_EQ(forge_view_check(&v), FORGE_OK) << forge_last_error();
}

// Guard, not a regression test: the original code already divided byte_len
// before converting it, so this passes on the original too. It pins the
// unsigned comparison the check depends on. A signed conversion of byte_len
// before the division would make 2^63+3 negative. data is a stand-in pointer;
// the check never reads it.
TEST_F(FfiLoanTest, GuardByteLenAboveInt64MaxStaysUnsigned) {
  // byte_len = 2^63 + 3 holds floor((2^63+3)/4) = 2^61 elements.
  const uint64_t kByteLen = (uint64_t{1} << 63) + 3;
  float data[1] = {};
  int64_t strides[1] = {1};
  int64_t too_big_shape[1] = {(int64_t{1} << 61) + 1};
  ExpectRejected(view_of(data, too_big_shape, strides, 1, kByteLen),
                 "forge_view_check: view requires");

  int64_t fits_shape[1] = {int64_t{1} << 61};
  const forge_view_t fits = view_of(data, fits_shape, strides, 1, kByteLen);
  EXPECT_EQ(forge_view_check(&fits), FORGE_OK) << forge_last_error();
}

// --- model -------------------------------------------------------------------

// With every weight in F32.
std::uint64_t weight_bytes_of(const models::DecoderWeights& w) {
  std::uint64_t n = 0;
  const auto add = [&](const forge::Tensor& t) {
    std::uint64_t size = 4;
    for (const forge::Dim d : t.sizes()) size *= static_cast<std::uint64_t>(d);
    n += size;
  };
  add(w.embedding);
  add(w.final_gain);
  if (w.head) add(*w.head);
  for (const models::DecoderLayerWeights& l : w.layers) {
    for (const forge::Tensor* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate,
                                   &l.w_up, &l.w_down, &l.g1, &l.g2}) {
      add(*t);
    }
    for (const auto* t : {&l.bq, &l.bk, &l.bv}) {
      if (*t) add(**t);
    }
  }
  return n;
}

TEST(FfiModel, InfoDescribesTheModel) {
  for (const std::string& dir : {kTied, kUntied}) {
    SCOPED_TRACE(dir);
    const Model m(dir);
    const models::LoadedModel direct =
        models::load_model(dir, {.weights = models::WeightType::Auto});
    EXPECT_EQ(m.info.vocab_size, direct.config.vocab);
    EXPECT_EQ(m.info.max_positions, direct.config.max_positions);
    EXPECT_EQ(m.info.weight_bytes, models::weight_bytes(direct.weights));
    EXPECT_EQ(m.info.weights,
              dir == kTied ? FORGE_WEIGHTS_BF16 : FORGE_WEIGHTS_F32);
    const Model f32(dir, FORGE_BACKEND_CPU, FORGE_WEIGHTS_F32);
    EXPECT_EQ(f32.info.weight_bytes, weight_bytes_of(direct.weights));
    ASSERT_NE(m.info.stop_ids, nullptr);
    const std::vector<std::int32_t> stops(
        m.info.stop_ids, m.info.stop_ids + m.info.stop_id_count);
    EXPECT_EQ(stops, dir == kTied ? (std::vector<std::int32_t>{1969, 1971})
                                  : (std::vector<std::int32_t>{1, 2}));
    // do_sample false, everything else absent.
    EXPECT_EQ(m.info.sampling.greedy, 1u);
    EXPECT_EQ(m.info.sampling.temperature, 1.0f);
    EXPECT_EQ(m.info.sampling.top_k, 0);
    EXPECT_EQ(m.info.sampling.top_p, 1.0f);
    EXPECT_EQ(m.info.sampling.repetition_penalty, 1.0f);
    EXPECT_EQ(m.info.sampling.reserved, 0u);
    EXPECT_EQ(m.info.sampling.seed, 0u);
  }
}

TEST(FfiModel, StopIdsOutsideTheVocabularyAreLeftOutAndDefaultsAreRead) {
  const ScratchModel scratch(kUntied);
  scratch.write("generation_config.json",
                R"({"eos_token_id": [100000, 2, 257], "temperature": 0.5,
                    "top_k": 9, "top_p": 0.25, "repetition_penalty": 1.5,
                    "do_sample": true})");
  const Model m(scratch.dir.string());
  const models::LoadedModel direct = models::load_model(scratch.dir);
  std::vector<std::int32_t> expected;
  for (const std::int64_t id : models::generation_stop_ids(direct)) {
    if (id < direct.config.vocab) {
      expected.push_back(static_cast<std::int32_t>(id));
    }
  }
  const std::vector<std::int32_t> stops(m.info.stop_ids,
                                        m.info.stop_ids + m.info.stop_id_count);
  EXPECT_EQ(stops, expected);
  EXPECT_LT(stops.size(), models::generation_stop_ids(direct).size());
  EXPECT_EQ(m.info.sampling.greedy, 0u);
  EXPECT_EQ(m.info.sampling.temperature, 0.5f);
  EXPECT_EQ(m.info.sampling.top_k, 9);
  EXPECT_EQ(m.info.sampling.top_p, 0.25f);
  EXPECT_EQ(m.info.sampling.repetition_penalty, 1.5f);

  // No stop id left (config.json of this model has none): still a pointer.
  scratch.write("generation_config.json", R"({"eos_token_id": 100000})");
  const Model none(scratch.dir.string());
  EXPECT_NE(none.info.stop_ids, nullptr);
  EXPECT_EQ(none.info.stop_id_count, 0u);
}

TEST(FfiModel, BadDirectoriesAreBadModel) {
  const ScratchModel missing(kUntied);
  fs::remove(missing.dir / "model.safetensors");
  const ScratchModel broken(kUntied);
  broken.write("config.json", "{");
  const ScratchModel truncated(kUntied);
  fs::resize_file(truncated.dir / "model.safetensors", 100);
  const std::string dirs[] = {"",
                              "/nonexistent/forge-model",
                              kUntied + "/config.json",
                              missing.dir.string(),
                              broken.dir.string(),
                              truncated.dir.string()};
  for (const std::string& dir : dirs) {
    forge_model_t* out = nullptr;
    EXPECT_EQ(forge_model_load(dir.c_str(), FORGE_BACKEND_CPU,
                               FORGE_WEIGHTS_AUTO, &out),
              FORGE_BAD_MODEL)
        << dir << ": " << forge_last_error();
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(message_contains("forge_model_load: ")) << forge_last_error();
  }
}

TEST(FfiModel, BackendSelectionInfoAndStats) {
  // Invalid backend numbers are FORGE_INVALID_ARG.
  for (const std::uint32_t bad : {3u, 99u, UINT32_MAX}) {
    forge_model_t* out = nullptr;
    EXPECT_EQ(forge_model_load(kUntied.c_str(), bad, FORGE_WEIGHTS_AUTO, &out),
              FORGE_INVALID_ARG);
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(message_contains("unknown backend")) << forge_last_error();
  }

  // CPU model info fields and session stats.
  {
    const Model m(kUntied, FORGE_BACKEND_CPU);
    EXPECT_EQ(m.info.backend, FORGE_BACKEND_CPU);
    EXPECT_EQ(m.info.weights, FORGE_WEIGHTS_F32);
    ASSERT_NE(m.info.device_name, nullptr);
    ASSERT_NE(m.info.fallback_reason, nullptr);
    EXPECT_STREQ(m.info.device_name, "");
    EXPECT_STREQ(m.info.fallback_reason, "");

    const forge_session_options_t o = options(16, 4);
    std::uint64_t expected_bytes = 0;
    ASSERT_EQ(forge_session_bytes(m.handle, &o, &expected_bytes), FORGE_OK);
    Session s(m, o);
    forge_session_stats_t stats{};
    EXPECT_EQ(forge_session_stats(s.handle, nullptr), FORGE_INVALID_ARG);
    ASSERT_EQ(forge_session_stats(s.handle, &stats), FORGE_OK);
    EXPECT_EQ(stats.state_bytes, expected_bytes);
    EXPECT_EQ(stats.weight_bytes_shared, m.info.weight_bytes);
    EXPECT_EQ(stats.weight_bytes_copied, 0u);
    EXPECT_EQ(stats.gpu_command_buffers, 0u);
    EXPECT_EQ(stats.gpu_dispatches, 0u);
    EXPECT_EQ(stats.gpu_seconds, 0.0);
  }

  // AUTO matches host Metal availability without failing.
  {
    const Model m(kUntied, FORGE_BACKEND_AUTO);
    ASSERT_NE(m.info.device_name, nullptr);
    ASSERT_NE(m.info.fallback_reason, nullptr);
    if (m.info.backend == FORGE_BACKEND_CPU) {
      EXPECT_STRNE(m.info.fallback_reason, "");
      EXPECT_STREQ(m.info.device_name, "");
    } else {
      EXPECT_EQ(m.info.backend, FORGE_BACKEND_METAL);
      EXPECT_STREQ(m.info.fallback_reason, "");
      EXPECT_STRNE(m.info.device_name, "");
    }
  }

  // METAL fails with FORGE_UNAVAILABLE before reading files when unavailable.
  if (!forge::metal::availability().usable) {
    forge_model_t* out = nullptr;
    EXPECT_EQ(forge_model_load("/nonexistent/forge-metal-model",
                               FORGE_BACKEND_METAL, FORGE_WEIGHTS_AUTO, &out),
              FORGE_UNAVAILABLE)
        << forge_last_error();
    EXPECT_EQ(out, nullptr);
  }
}

TEST(FfiModel, WeightSelectionInfoAndGeneration) {
  for (const std::uint32_t bad : {5u, 99u, UINT32_MAX}) {
    forge_model_t* out = nullptr;
    EXPECT_EQ(forge_model_load("/nonexistent/forge-model", FORGE_BACKEND_CPU,
                               bad, &out),
              FORGE_INVALID_ARG);
    EXPECT_EQ(out, nullptr);
    EXPECT_TRUE(message_contains("unknown weights")) << forge_last_error();
  }

  struct Case {
    std::uint32_t c_type;
    models::WeightType cpp_type;
  };
  const Case cases[] = {
      {FORGE_WEIGHTS_F32, models::WeightType::F32},
      {FORGE_WEIGHTS_AUTO, models::WeightType::Auto},
      {FORGE_WEIGHTS_BF16, models::WeightType::BF16},
      {FORGE_WEIGHTS_INT8, models::WeightType::Int8},
      {FORGE_WEIGHTS_INT4, models::WeightType::Int4},
  };
  for (const std::string& dir : {kTied, kUntied}) {
    SCOPED_TRACE(dir);
    std::vector<std::uint32_t> f32_bits;
    for (const Case& tc : cases) {
      SCOPED_TRACE(tc.c_type);
      const Model m(dir, FORGE_BACKEND_CPU, tc.c_type);
      const models::LoadedModel direct =
          models::load_model(dir, {.weights = tc.cpp_type});
      const std::uint32_t want_c =
          direct.weight_type == models::WeightType::F32    ? FORGE_WEIGHTS_F32
          : direct.weight_type == models::WeightType::BF16 ? FORGE_WEIGHTS_BF16
          : direct.weight_type == models::WeightType::Int8 ? FORGE_WEIGHTS_INT8
                                                           : FORGE_WEIGHTS_INT4;
      EXPECT_EQ(m.info.weights, want_c);
      EXPECT_NE(m.info.weights, FORGE_WEIGHTS_AUTO);
      EXPECT_EQ(m.info.weight_bytes, models::weight_bytes(direct.weights));

      Session s(m, options(16, 4));
      ASSERT_EQ(s.prefill({1, 2, 3, 4}), FORGE_OK) << forge_last_error();
      const std::vector<std::uint32_t> bits = s.bits();
      ASSERT_EQ(bits.size(), static_cast<std::size_t>(m.info.vocab_size));
      if (tc.c_type == FORGE_WEIGHTS_F32) {
        f32_bits = bits;
      } else if (tc.c_type == FORGE_WEIGHTS_AUTO ||
                 (tc.c_type == FORGE_WEIGHTS_BF16 && dir == kTied)) {
        EXPECT_EQ(bits, f32_bits);
      }
      const std::vector<std::int32_t> gen = s.generate(4);
      EXPECT_EQ(gen.size(), 4u);
    }
  }
}

bool valid_utf8(const std::string& s) {
  for (std::size_t i = 0; i < s.size();) {
    const auto lead = static_cast<unsigned char>(s[i]);
    const std::size_t n = lead < 0x80             ? 1
                          : (lead & 0xE0) == 0xC0 ? 2
                          : (lead & 0xF0) == 0xE0 ? 3
                          : (lead & 0xF8) == 0xF0 ? 4
                                                  : 0;
    if (n == 0 || i + n > s.size()) return false;
    for (std::size_t k = 1; k < n; ++k) {
      if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
    }
    i += n;
  }
  return true;
}

TEST(FfiErrors, ALongMessageIsCutBetweenCharacters) {
  // Control bytes are escaped to four bytes each, so the message is longer
  // than the buffer; shifting by one byte at a time moves the cut through the
  // two-byte characters.
  std::size_t longest = 0;
  for (int shift = 0; shift < 8; ++shift) {
    std::string dir = "/nonexistent/" + std::string(shift, 'a');
    for (int i = 0; i < 180; ++i) dir += '\x01';
    for (int i = 0; i < 150; ++i) dir += "\u00e9";
    forge_model_t* out = nullptr;
    ASSERT_EQ(forge_model_load(dir.c_str(), FORGE_BACKEND_CPU,
                               FORGE_WEIGHTS_AUTO, &out),
              FORGE_BAD_MODEL);
    const std::string message = forge_last_error();
    EXPECT_TRUE(valid_utf8(message)) << shift;
    EXPECT_LE(message.size(), 1023u);
    longest = std::max(longest, message.size());
  }
  EXPECT_GE(longest, 1022u) << "no message reached the cut";
}

TEST(FfiErrors, LongMessageCutInsideMultiByteCharactersAtEveryOffset) {
  const std::string chars[] = {"\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80"};
  for (const std::string& utf8_char : chars) {
    const std::size_t w = utf8_char.size();
    SCOPED_TRACE("width " + std::to_string(w));
    std::set<std::size_t> seen_lengths;
    for (std::size_t shift = 0; shift < w; ++shift) {
      std::string dir = "/nonexistent/" + std::string(shift, 'a');
      for (int i = 0; i < 180; ++i) dir += '\x01';
      for (int i = 0; i < 150; ++i) dir += utf8_char;
      forge_model_t* out = nullptr;
      ASSERT_EQ(forge_model_load(dir.c_str(), FORGE_BACKEND_CPU,
                                 FORGE_WEIGHTS_AUTO, &out),
                FORGE_BAD_MODEL);
      const std::string msg = forge_last_error();
      EXPECT_TRUE(valid_utf8(msg)) << "shift " << shift;
      EXPECT_LE(msg.size(), 1023u) << "shift " << shift;
      EXPECT_GE(msg.size(), 1023u - (w - 1)) << "shift " << shift;
      ASSERT_GE(msg.size(), w);
      EXPECT_EQ(msg.substr(msg.size() - w), utf8_char) << "shift " << shift;
      seen_lengths.insert(msg.size());
    }
    EXPECT_EQ(seen_lengths.size(), w);
  }
}

TEST(FfiErrors, LastErrorIsPerThread) {
  forge_model_t* out = nullptr;
  ASSERT_EQ(forge_model_load("", FORGE_BACKEND_CPU, FORGE_WEIGHTS_AUTO, &out),
            FORGE_BAD_MODEL);
  std::string other = "unset";
  std::thread([&] { other = forge_last_error(); }).join();
  EXPECT_EQ(other, "");
  EXPECT_TRUE(message_contains("forge_model_load"));
}

// --- sessions ----------------------------------------------------------------

TEST(FfiSession, LogitsAndIdsMatchTheDirectDecoderBitForBit) {
  forge_sampling_t drawn = neutral(1234);
  drawn.temperature = 0.8f;
  drawn.top_k = 40;
  drawn.top_p = 0.9f;
  drawn.repetition_penalty = 1.3f;
  for (const std::string& dir : {kTied, kUntied}) {
    for (const forge_sampling_t& s : {greedy(), drawn}) {
      SCOPED_TRACE(dir + (s.greedy != 0 ? " greedy" : " drawn"));
      const Model m(dir);
      Session session(m, options(48, 4, s));

      const models::LoadedModel direct = models::load_model(dir);
      models::KvCache cache(direct.config, 48);
      models::CachedDecoderOptions o;
      o.capacity = 48;
      o.max_chunk = 4;
      models::CachedDecoder decoder(direct.config, direct.weights, o);
      sampling::Sampler sampler(m.vocab(),
                                {s.temperature, s.top_k, s.top_p,
                                 s.repetition_penalty, s.greedy == 1},
                                s.seed);

      std::vector<std::int32_t> history = some_ids(11, m.vocab());
      ASSERT_EQ(session.prefill(history), FORGE_OK) << forge_last_error();
      std::span<const float> logits = decoder.prefill(cache, history);
      for (int step = 0; step < 30; ++step) {
        const std::vector<std::uint32_t> bits = session.bits();
        ASSERT_EQ(bits.size(), logits.size());
        ASSERT_EQ(std::memcmp(bits.data(), logits.data(), bits.size() * 4), 0)
            << "step " << step;
        const std::int32_t id = session.sample();
        ASSERT_EQ(id, sampler.sample(logits, history)) << "step " << step;
        history.push_back(id);
        ASSERT_EQ(forge_session_decode(session.handle, id, nullptr), FORGE_OK);
        logits = decoder.decode(cache, id);
        ASSERT_EQ(session.length(), cache.length());
      }
    }
  }
}

TEST(FfiSession, BytesAreThoseOfCacheAndScratch) {
  const Model m;
  const models::LoadedModel direct = models::load_model(kUntied);
  for (const std::int64_t chunk : {0, 1, 7, 1000}) {
    const forge_session_options_t o = options(40, chunk);
    std::uint64_t bytes = 0;
    ASSERT_EQ(forge_session_bytes(m.handle, &o, &bytes), FORGE_OK);
    models::CachedDecoderOptions d;
    d.capacity = 40;
    if (chunk != 0) d.max_chunk = chunk;
    EXPECT_EQ(bytes,
              models::KvCache::bytes_required(direct.config, 40) +
                  models::CachedDecoder::bytes_required(direct.config, d))
        << chunk;
  }
}

TEST(FfiSession, BadOptionsAreRefused) {
  const Model m;
  std::vector<forge_session_options_t> bad = {options(0), options(-1),
                                              options(m.info.max_positions + 1),
                                              options(8, -1)};
  const std::size_t bad_shapes = bad.size();
  const auto with = [&](auto change) {
    forge_sampling_t s = neutral();
    change(s);
    bad.push_back(options(8, 0, s));
  };
  with([](forge_sampling_t& s) { s.temperature = -1.0f; });
  with([](forge_sampling_t& s) { s.temperature = NAN; });
  with([](forge_sampling_t& s) { s.top_k = -1; });
  with([](forge_sampling_t& s) { s.top_p = 0.0f; });
  with([](forge_sampling_t& s) { s.top_p = 1.5f; });
  with([](forge_sampling_t& s) { s.repetition_penalty = 0.0f; });
  with([](forge_sampling_t& s) { s.greedy = 2; });
  with([](forge_sampling_t& s) { s.reserved = 1; });

  Session session(m, options(8, 0, penalised()));
  Session control(m, options(8, 0, penalised()));
  ASSERT_EQ(session.prefill({1, 2}), FORGE_OK);
  ASSERT_EQ(control.prefill({1, 2}), FORGE_OK);
  for (std::size_t i = 0; i < bad.size(); ++i) {
    SCOPED_TRACE(i);
    forge_session_t* out = nullptr;
    EXPECT_EQ(forge_session_create(m.handle, &bad[i], &out), FORGE_INVALID_ARG)
        << forge_last_error();
    EXPECT_EQ(out, nullptr);
    if (i < bad_shapes) {
      std::uint64_t bytes = 5;
      EXPECT_EQ(forge_session_bytes(m.handle, &bad[i], &bytes),
                FORGE_INVALID_ARG);
      EXPECT_EQ(bytes, 5u);
    } else {
      EXPECT_EQ(forge_session_set_sampling(session.handle, &bad[i].sampling),
                FORGE_INVALID_ARG);
    }
  }
  // The refused set_sampling calls left the sampler where it was.
  EXPECT_EQ(session.draws(), control.draws());
}

TEST(FfiSession, ARefusedCallChangesNothing) {
  const Model m;
  Session session(m, options(8, 2, penalised()));
  Session control(m, options(8, 2, penalised()));
  ASSERT_EQ(session.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  ASSERT_EQ(control.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  const std::vector<std::uint32_t> before = session.bits();
  forge_loan_t loan{};
  forge_view_t view{};
  ASSERT_EQ(forge_session_logits(session.handle, &loan, &view), FORGE_OK);

  forge_session_t* const s = session.handle;
  const std::int32_t good[4] = {1, 2, 3, 4};
  const std::int32_t low[2] = {1, -1};
  const std::int32_t high[3] = {1, 2, m.vocab()};
  struct Refusal {
    forge_status expected;
    forge_status got;
  };
  const Refusal refusals[] = {
      {FORGE_INVALID_ARG, forge_session_prefill(s, good, 0, nullptr)},
      {FORGE_INVALID_ARG, forge_session_prefill(s, low, 2, nullptr)},
      {FORGE_INVALID_ARG, forge_session_prefill(s, high, 3, nullptr)},
      {FORGE_CAPACITY, forge_session_prefill(s, good, 4, nullptr)},
      {FORGE_CAPACITY, forge_session_prefill(s, good, UINT64_MAX, nullptr)},
      {FORGE_INVALID_ARG, forge_session_decode(s, -1, nullptr)},
      {FORGE_INVALID_ARG, forge_session_decode(s, m.vocab(), nullptr)},
      {FORGE_INVALID_ARG, forge_session_truncate(s, -1)},
      {FORGE_INVALID_ARG, forge_session_truncate(s, 6)},
  };
  for (std::size_t i = 0; i < std::size(refusals); ++i) {
    EXPECT_EQ(refusals[i].got, refusals[i].expected) << "refusal " << i;
  }
  EXPECT_EQ(session.length(), 5);
  EXPECT_EQ(forge_loan_consume(s, loan), FORGE_OK) << forge_last_error();
  EXPECT_EQ(session.bits(), before);
  // The ids and the random numbers are where they were.
  EXPECT_EQ(session.draws(), control.draws());

  // At full capacity one more id does not fit.
  ASSERT_EQ(session.prefill({6, 7, 8}), FORGE_OK);
  const std::vector<std::uint32_t> full = session.bits();
  EXPECT_EQ(forge_session_decode(s, 1, nullptr), FORGE_CAPACITY);
  EXPECT_TRUE(message_contains("forge_session_decode"));
  EXPECT_EQ(session.length(), 8);
  EXPECT_EQ(session.bits(), full);
}

TEST(FfiSession, TruncateForgetsTheIds) {
  const Model m;
  Session session(m, options(128, 0, penalised()));
  Session control(m, options(128, 0, penalised()));
  const std::vector<std::int32_t> ids = some_ids(100, m.vocab());
  ASSERT_EQ(session.prefill(ids), FORGE_OK);
  ASSERT_EQ(forge_session_truncate(session.handle, 10), FORGE_OK);
  EXPECT_EQ(session.length(), 10);
  ASSERT_EQ(session.prefill({200, 201}), FORGE_OK);
  std::vector<std::int32_t> expected(ids.begin(), ids.begin() + 10);
  expected.insert(expected.end(), {200, 201});
  ASSERT_EQ(control.prefill(expected), FORGE_OK);
  EXPECT_EQ(session.bits(), control.bits());
  EXPECT_EQ(session.draws(), control.draws());
}

TEST(FfiSession, ResettingTheSamplingRepeatsTheIds) {
  const Model m;
  const forge_sampling_t s = neutral(99);
  Session session(m, options(32, 0, s));
  ASSERT_EQ(session.prefill({1, 2, 3}), FORGE_OK);
  const std::vector<std::int32_t> first = session.draws();
  EXPECT_NE(session.draws(), first);
  ASSERT_EQ(forge_session_set_sampling(session.handle, &s), FORGE_OK);
  EXPECT_EQ(session.draws(), first);
  const forge_sampling_t other = neutral(100);
  ASSERT_EQ(forge_session_set_sampling(session.handle, &other), FORGE_OK);
  EXPECT_NE(session.draws(), first);
}

TEST(FfiSession, TheModelMayBeFreedBeforeItsSessions) {
  Model m;
  Session session(m, options(32));
  Session control(m, options(32));
  ASSERT_EQ(control.prefill({1, 2, 3}), FORGE_OK);
  const std::vector<std::int32_t> expected = control.generate(8);
  m.release();
  ASSERT_EQ(session.prefill({1, 2, 3}), FORGE_OK) << forge_last_error();
  EXPECT_EQ(session.generate(8), expected);
}

TEST(FfiSession, NonFiniteLogitsDoNotConsumeTheLoan) {
  // Every weight byte 0x7f: finite, and so large that the forward pass
  // overflows.
  const ScratchModel scratch(kUntied);
  std::string file = scratch.read("model.safetensors");
  std::uint64_t header = 0;
  ASSERT_GE(file.size(), 8u);
  std::memcpy(&header, file.data(), 8);
  ASSERT_LT(8 + header, file.size());
  std::fill(file.begin() + static_cast<std::ptrdiff_t>(8 + header), file.end(),
            '\x7f');
  scratch.write("model.safetensors", file);
  const Model m(scratch.dir.string());
  Session session(m, options(8));
  ASSERT_EQ(session.prefill({1, 2, 3}), FORGE_OK) << forge_last_error();
  forge_loan_t loan{};
  forge_view_t view{};
  ASSERT_EQ(forge_session_logits(session.handle, &loan, &view), FORGE_OK);
  ASSERT_TRUE(std::any_of(view.data, view.data + view.shape[0],
                          [](float x) { return std::isnan(x); }));
  std::int32_t id = -7;
  EXPECT_EQ(forge_session_sample(session.handle, loan, &id), FORGE_RUNTIME);
  EXPECT_TRUE(message_contains("NaN")) << forge_last_error();
  EXPECT_EQ(id, -7);
  EXPECT_EQ(forge_loan_consume(session.handle, loan), FORGE_OK);
}

// Byte range [begin, end) of `name` inside a safetensors buffer.
std::pair<std::size_t, std::size_t> tensor_byte_range(const std::string& file,
                                                      const char* name) {
  std::uint64_t header_len = 0;
  std::memcpy(&header_len, file.data(), 8);
  const std::string_view json(file.data() + 8,
                              static_cast<std::size_t>(header_len));
  const forge::formats::JsonValue root = forge::formats::parse_json(json);
  const forge::formats::JsonValue* entry = root.find(name);
  const forge::formats::JsonValue* offsets =
      entry != nullptr ? entry->find("data_offsets") : nullptr;
  const std::size_t payload = 8 + static_cast<std::size_t>(header_len);
  const auto begin = static_cast<std::size_t>(offsets->as_array()[0].as_int());
  const auto end = static_cast<std::size_t>(offsets->as_array()[1].as_int());
  return {payload + begin, payload + end};
}

TEST(FfiSession, FailedSampleDoesNotAdvanceRandomNumbers) {
  // Finite weights that make token 0 produce NaN, token 1 produce all +Inf
  // (sampleable and RNG-consuming), and token 2 produce all -Inf.
  const ScratchModel scratch(kUntied);
  std::string file = scratch.read("model.safetensors");
  const auto [emb_begin, emb_end] =
      tensor_byte_range(file, "model.embed_tokens.weight");
  const auto [norm_begin, norm_end] =
      tensor_byte_range(file, "model.norm.weight");
  const auto [head_begin, head_end] = tensor_byte_range(file, "lm_head.weight");
  const std::size_t d = 12;
  ASSERT_GE(emb_end - emb_begin, 3 * d * sizeof(float));
  std::vector<float> emb_rows(3 * d, 0.0f);
  // Token 0: (+Inf) + (-Inf) = NaN.
  emb_rows[0 * d] = 1e10f;
  emb_rows[0 * d + 1] = -1e10f;
  // Token 1: (+Inf) + (+Inf) = +Inf.
  emb_rows[1 * d] = 1e10f;
  emb_rows[1 * d + 1] = 1e10f;
  // Token 2: (-Inf) + (-Inf) = -Inf.
  emb_rows[2 * d] = -1e10f;
  emb_rows[2 * d + 1] = -1e10f;
  std::memcpy(file.data() + emb_begin, emb_rows.data(),
              emb_rows.size() * sizeof(float));

  ASSERT_EQ(norm_end - norm_begin, d * sizeof(float));
  std::vector<float> norm(d, 0.0f);
  // Finite gain large enough that mul_gain_rows overflows n[0], n[1] to +/-Inf
  // before matmul, avoiding fma(finite, finite, +Inf) == +Inf.
  norm[0] = 3e38f;
  norm[1] = 3e38f;
  std::memcpy(file.data() + norm_begin, norm.data(), norm_end - norm_begin);

  const std::size_t head_floats = (head_end - head_begin) / sizeof(float);
  const std::size_t vocab = head_floats / d;
  std::vector<float> head(head_floats, 0.0f);
  for (std::size_t v = 0; v < vocab; ++v) {
    head[v * d] = 1.0f;
    head[v * d + 1] = 1.0f;
  }
  std::memcpy(file.data() + head_begin, head.data(), head_end - head_begin);
  scratch.write("model.safetensors", file);

  const Model m(scratch.dir.string());
  struct Case {
    std::int32_t bad_token;
    const char* expected_msg;
    bool expect_nan;
  };
  const Case cases[] = {{0, "NaN", true}, {2, "-Inf", false}};
  for (const Case& c : cases) {
    SCOPED_TRACE(c.expected_msg);
    Session session(m, options(16, 0, neutral(7)));
    Session control(m, options(16, 0, neutral(7)));
    ASSERT_EQ(session.prefill({c.bad_token}), FORGE_OK) << forge_last_error();
    forge_loan_t loan{};
    forge_view_t view{};
    ASSERT_EQ(forge_session_logits(session.handle, &loan, &view), FORGE_OK);
    if (c.expect_nan) {
      ASSERT_TRUE(std::any_of(view.data, view.data + view.shape[0],
                              [](float x) { return std::isnan(x); }));
    } else {
      ASSERT_TRUE(std::all_of(view.data, view.data + view.shape[0],
                              [](float x) { return x == -INFINITY; }));
    }
    std::int32_t id = -7;
    EXPECT_EQ(forge_session_sample(session.handle, loan, &id), FORGE_RUNTIME);
    EXPECT_TRUE(message_contains(c.expected_msg)) << forge_last_error();
    EXPECT_EQ(id, -7);
    EXPECT_EQ(forge_loan_consume(session.handle, loan), FORGE_OK);

    ASSERT_EQ(forge_session_truncate(session.handle, 0), FORGE_OK);
    ASSERT_EQ(session.prefill({1}), FORGE_OK) << forge_last_error();
    ASSERT_EQ(control.prefill({1}), FORGE_OK) << forge_last_error();
    const std::vector<std::int32_t> got = session.draws();
    const std::vector<std::int32_t> want = control.draws();
    EXPECT_EQ(got, want);
    EXPECT_NE(control.draws(), want);
  }
}

TEST(FfiSession, LogitsViewRemainsReadableAfterConsumeSampleAndRefusals) {
  const Model m;
  Session session(m, options(8, 2, penalised(11)));
  ASSERT_EQ(session.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  forge_session_t* const s = session.handle;

  forge_loan_t loan1{};
  forge_view_t view1{};
  ASSERT_EQ(forge_session_logits(s, &loan1, &view1), FORGE_OK);
  const auto n = static_cast<std::size_t>(view1.shape[0]);
  std::vector<std::uint32_t> expected(n);
  std::memcpy(expected.data(), view1.data, n * 4);
  const auto check_view = [&](const forge_view_t& v) {
    ASSERT_EQ(forge_view_check(&v), FORGE_OK) << forge_last_error();
    ASSERT_EQ(static_cast<std::size_t>(v.shape[0]), n);
    EXPECT_EQ(std::memcmp(v.data, expected.data(), n * 4), 0);
  };

  ASSERT_EQ(forge_loan_consume(s, loan1), FORGE_OK);
  check_view(view1);

  forge_loan_t loan2{};
  forge_view_t view2{};
  std::int32_t id = -1;
  ASSERT_EQ(forge_session_logits(s, &loan2, &view2), FORGE_OK);
  ASSERT_EQ(forge_session_sample(s, loan2, &id), FORGE_OK);
  check_view(view1);
  check_view(view2);

  forge_loan_t loan3{};
  forge_view_t view3{};
  ASSERT_EQ(forge_session_logits(s, &loan3, &view3), FORGE_OK);
  const std::int32_t good[4] = {1, 2, 3, 4};
  const std::int32_t bad_low[1] = {-1};
  const std::int32_t bad_high[1] = {m.vocab()};
  forge_sampling_t bad_sampling = neutral();
  bad_sampling.top_p = 0.0f;
  forge_loan_t dummy_loan{};
  forge_view_t dummy_view{};
  std::int64_t len = 0;

  const std::pair<forge_status, forge_status> refusals[] = {
      {FORGE_INVALID_ARG, forge_session_prefill(s, good, 0, nullptr)},
      {FORGE_INVALID_ARG, forge_session_prefill(s, nullptr, 1, nullptr)},
      {FORGE_INVALID_ARG, forge_session_prefill(s, bad_low, 1, nullptr)},
      {FORGE_INVALID_ARG, forge_session_prefill(s, bad_high, 1, nullptr)},
      {FORGE_CAPACITY, forge_session_prefill(s, good, 4, nullptr)},
      {FORGE_INVALID_ARG, forge_session_decode(s, -1, nullptr)},
      {FORGE_INVALID_ARG, forge_session_decode(s, m.vocab(), nullptr)},
      {FORGE_INVALID_ARG, forge_session_truncate(s, -1)},
      {FORGE_INVALID_ARG, forge_session_truncate(s, 6)},
      {FORGE_INVALID_ARG, forge_session_set_sampling(s, &bad_sampling)},
      {FORGE_INVALID_ARG, forge_session_set_sampling(s, nullptr)},
      {FORGE_STALE_LOAN, forge_loan_consume(s, loan1)},
      {FORGE_STALE_LOAN, forge_session_sample(s, loan1, &id)},
      {FORGE_INVALID_ARG, forge_session_sample(s, loan3, nullptr)},
      {FORGE_INVALID_ARG, forge_session_logits(s, nullptr, &dummy_view)},
      {FORGE_INVALID_ARG, forge_session_logits(s, &dummy_loan, nullptr)},
      {FORGE_INVALID_ARG, forge_session_length(s, nullptr)},
  };
  for (std::size_t i = 0; i < std::size(refusals); ++i) {
    SCOPED_TRACE("refusal " + std::to_string(i));
    EXPECT_EQ(refusals[i].second, refusals[i].first);
    check_view(view1);
  }
  EXPECT_EQ(forge_session_length(s, &len), FORGE_OK);
  EXPECT_EQ(len, 5);
  EXPECT_EQ(forge_loan_consume(s, loan3), FORGE_OK);

  ASSERT_EQ(session.prefill({6, 7, 8}), FORGE_OK);
  forge_loan_t loan_full{};
  forge_view_t view_full{};
  ASSERT_EQ(forge_session_logits(s, &loan_full, &view_full), FORGE_OK);
  std::vector<std::uint32_t> expected_full(n);
  std::memcpy(expected_full.data(), view_full.data, n * 4);
  EXPECT_EQ(forge_session_decode(s, 1, nullptr), FORGE_CAPACITY);
  EXPECT_EQ(forge_view_check(&view_full), FORGE_OK);
  EXPECT_EQ(std::memcmp(view_full.data, expected_full.data(), n * 4), 0);
}

TEST(FfiSession, TruncateLeavesRandomNumbersAlone) {
  const Model m;
  Session session(m, options(32, 0, penalised(42)));
  Session control(m, options(32, 0, penalised(42)));
  Session fresh(m, options(32, 0, penalised(42)));
  ASSERT_EQ(session.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  ASSERT_EQ(control.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  ASSERT_EQ(fresh.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(session.sample(), control.sample());
  }
  ASSERT_EQ(forge_session_truncate(session.handle, 2), FORGE_OK);
  ASSERT_EQ(session.prefill({3, 4, 5}), FORGE_OK);
  const std::vector<std::int32_t> got = session.draws();
  const std::vector<std::int32_t> want = control.draws();
  EXPECT_EQ(got, want);
  EXPECT_NE(fresh.draws(), want);
}

// --- cancellation ------------------------------------------------------------

TEST(FfiCancel, ASetFlagStopsTheCallAndStaysSet) {
  const Model m;
  Session session(m, options(32, 4, penalised()));
  Session control(m, options(32, 4, penalised()));
  Cancel cancel;
  ASSERT_EQ(session.prefill({1, 2, 3}, cancel.handle), FORGE_OK);
  forge_loan_t loan{};
  forge_view_t view{};
  ASSERT_EQ(forge_session_logits(session.handle, &loan, &view), FORGE_OK);

  cancel.set(true);
  EXPECT_EQ(session.prefill({4, 5}, cancel.handle), FORGE_CANCELLED);
  EXPECT_EQ(forge_session_decode(session.handle, 4, cancel.handle),
            FORGE_CANCELLED);
  EXPECT_EQ(session.length(), 3);
  EXPECT_EQ(forge_loan_consume(session.handle, loan), FORGE_STALE_LOAN);
  EXPECT_EQ(forge_session_logits(session.handle, &loan, &view),
            FORGE_INVALID_ARG);
  // A refusal is reported before the flag is looked at.
  EXPECT_EQ(forge_session_decode(session.handle, -1, cancel.handle),
            FORGE_INVALID_ARG);

  cancel.set(false);
  ASSERT_EQ(session.prefill({4, 5}, cancel.handle), FORGE_OK);
  ASSERT_EQ(control.prefill({1, 2, 3, 4, 5}), FORGE_OK);
  EXPECT_EQ(session.bits(), control.bits());
  EXPECT_EQ(session.draws(), control.draws());
}

// Another thread sets the flag while prefill runs. Its delay is searched until
// a call has stopped part of the way; what is checked holds for any delay.
TEST(FfiCancel, APrefillCancelledPartWayResumes) {
  const Model m;
  constexpr std::int64_t kChunk = 2;
  const std::vector<std::int32_t> ids = some_ids(128, m.vocab());
  Session control(m, options(128, kChunk, penalised()));
  ASSERT_EQ(control.prefill(ids), FORGE_OK);
  const std::vector<std::uint32_t> bits = control.bits();
  const std::vector<std::int32_t> draws = control.draws();

  Session session(m, options(128, kChunk, penalised()));
  Cancel cancel;
  long spin = 1000;
  int partial = 0;
  for (int attempt = 0; attempt < 2000 && partial < 3; ++attempt) {
    ASSERT_EQ(forge_session_truncate(session.handle, 0), FORGE_OK);
    const forge_sampling_t s = penalised();
    ASSERT_EQ(forge_session_set_sampling(session.handle, &s), FORGE_OK);
    cancel.set(false);
    std::atomic<bool> started{false};
    std::thread canceller([&] {
      while (!started.load()) {
      }
      for (std::atomic<long> i{0}; i.load() < spin; i.fetch_add(1)) {
      }
      cancel.set(true);
    });
    started.store(true);
    const forge_status status = session.prefill(ids, cancel.handle);
    canceller.join();
    const std::int64_t done = session.length();
    if (status == FORGE_OK) {
      ASSERT_EQ(done, 128);
      spin /= 2;
      continue;
    }
    ASSERT_EQ(status, FORGE_CANCELLED) << forge_last_error();
    ASSERT_LT(done, 128);
    ASSERT_EQ(done % kChunk, 0);
    if (done == 0) {
      spin = spin * 3 / 2 + 100;
      continue;
    }
    ++partial;
    const std::vector<std::int32_t> rest(ids.begin() + done, ids.end());
    ASSERT_EQ(session.prefill(rest), FORGE_OK) << forge_last_error();
    ASSERT_EQ(session.length(), 128);
    ASSERT_EQ(session.bits(), bits) << "resumed after " << done;
    // The penalty saw every id, those of the cancelled call included.
    ASSERT_EQ(session.draws(), draws) << "resumed after " << done;
  }
  EXPECT_GT(partial, 0) << "no call was stopped part of the way";
}

TEST(FfiThreads, SessionsOnOneModelRunAtOnceWhileAnotherThreadCancels) {
  Model m;
  constexpr int kThreads = 4;
  constexpr int kSteps = 40;
  std::vector<std::vector<std::int32_t>> expected;
  for (int t = 0; t < kThreads; ++t) {
    Session s(m, options(64, 2, penalised(static_cast<std::uint64_t>(t))));
    ASSERT_EQ(s.prefill({t + 1, 2, 3}), FORGE_OK);
    expected.push_back(s.generate(kSteps));
  }
  std::vector<std::unique_ptr<Session>> sessions;
  for (int t = 0; t < kThreads; ++t) {
    sessions.push_back(std::make_unique<Session>(
        m, options(64, 2, penalised(static_cast<std::uint64_t>(t)))));
  }
  m.release();

  Cancel cancel;
  std::atomic<int> running{kThreads};
  std::thread canceller([&] {
    while (running.load() > 0) {
      cancel.set(true);
      std::this_thread::yield();
      cancel.set(false);
      for (std::atomic<int> i{0}; i.load() < 20000; i.fetch_add(1)) {
      }
    }
    cancel.set(false);
  });
  std::vector<std::vector<std::int32_t>> got(kThreads);
  std::vector<std::thread> workers;
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      Session& s = *sessions[static_cast<std::size_t>(t)];
      const std::int32_t prompt[3] = {t + 1, 2, 3};
      const auto append = [&](const std::int32_t* ids, std::int64_t count) {
        const std::int64_t end = s.length() + count;
        for (;;) {
          const std::int64_t left = end - s.length();
          const forge_status st = forge_session_prefill(
              s.handle, ids + (count - left), static_cast<std::uint64_t>(left),
              cancel.handle);
          if (st == FORGE_OK) return;
          if (st != FORGE_CANCELLED) {
            ADD_FAILURE() << forge_last_error();
            return;
          }
          std::this_thread::yield();
        }
      };
      append(prompt, 3);
      for (int i = 0; i < kSteps; ++i) {
        const std::int32_t id = s.sample();
        got[static_cast<std::size_t>(t)].push_back(id);
        append(&id, 1);
      }
      running.fetch_sub(1);
    });
  }
  for (std::thread& w : workers) w.join();
  canceller.join();
  EXPECT_EQ(got, expected);
}

// --- allocation --------------------------------------------------------------

TEST(FfiAllocation, TenThousandStepsAllocateNothing) {
  const Model m;
  Session session(m, options(64, 4, penalised()));
  Cancel cancel;
  ASSERT_EQ(session.prefill(some_ids(8, m.vocab())), FORGE_OK);
  forge_session_t* const s = session.handle;
  const long before = g_alloc_calls.load();
  int failures = 0;
  for (int i = 0; i < 10000; ++i) {
    forge_loan_t loan{};
    forge_view_t view{};
    std::int32_t id = 0;
    std::int64_t length = 0;
    failures += forge_session_logits(s, &loan, &view) != FORGE_OK;
    failures += forge_loan_consume(s, loan) != FORGE_OK;
    failures += forge_session_logits(s, &loan, &view) != FORGE_OK;
    failures += forge_session_sample(s, loan, &id) != FORGE_OK;
    failures += forge_session_length(s, &length) != FORGE_OK;
    if (length == 64) failures += forge_session_truncate(s, 8) != FORGE_OK;
    failures += forge_session_decode(s, id, cancel.handle) != FORGE_OK;
  }
  EXPECT_EQ(g_alloc_calls.load(), before);
  EXPECT_EQ(failures, 0) << forge_last_error();
}

// Fails the (n+1)-th allocation of `call` for n = 0, 1, ... until it succeeds.
// The first success must come at n == total, the call's allocation count, so
// every allocation point has been failed once. After each failure `check` looks
// at what must not have changed.
template <typename Call, typename Check>
void Sweep(long total, Call call, Check check) {
  for (long n = 0;; ++n) {
    ASSERT_LE(n, total) << "the call never succeeded";
    g_allocs_until_failure = n;
    const forge_status st = call();
    g_allocs_until_failure = -1;
    if (st == FORGE_OK) {
      EXPECT_EQ(n, total) << "succeeded before every allocation was failed";
      return;
    }
    ASSERT_EQ(st, FORGE_OOM) << "failing allocation " << n << " of " << total
                             << ": " << forge_last_error();
    EXPECT_TRUE(message_contains("out of memory")) << forge_last_error();
    check(n);
  }
}

template <typename Call>
long CountAllocations(Call call) {
  g_alloc_calls = 0;
  EXPECT_EQ(call(), FORGE_OK) << forge_last_error();
  return g_alloc_calls.load();
}

TEST_F(FfiLoanTest, FailureAtEveryAllocationLeavesPreviousLoanUntouched) {
  float data[4] = {};
  int64_t shape[2] = {2, 2};
  int64_t strides[2] = {2, 1};
  const forge_view_t v = view_of(data, shape, strides, 2, sizeof(data));
  const auto call = [&] { return forge_view_check(&v); };
  const long total = CountAllocations(call);
  EXPECT_GT(total, 0);
  Sweep(total, call, [&](long) { ExpectPreviousLoanConsumable(); });
}

TEST(FfiAllocation, ModelLoadFailsCleanly) {
  forge_model_t* out = nullptr;
  const auto call = [&] {
    return forge_model_load(kTied.c_str(), FORGE_BACKEND_CPU,
                            FORGE_WEIGHTS_AUTO, &out);
  };
  ASSERT_EQ(call(), FORGE_OK);  // one-time allocations happen here
  ASSERT_EQ(forge_model_free(out), FORGE_OK);
  const long total = CountAllocations(call);
  ASSERT_EQ(forge_model_free(out), FORGE_OK);
  EXPECT_GT(total, 20);
  out = nullptr;
  Sweep(total, call, [&](long n) { ASSERT_EQ(out, nullptr) << n; });
  ASSERT_EQ(forge_model_free(out), FORGE_OK);
}

TEST(FfiAllocation, SessionCreateFailsCleanly) {
  const Model m;
  const forge_session_options_t o = options(32, 4);
  forge_session_t* out = nullptr;
  const auto call = [&] { return forge_session_create(m.handle, &o, &out); };
  ASSERT_EQ(call(), FORGE_OK);  // starts the worker threads
  ASSERT_EQ(forge_session_free(out), FORGE_OK);
  const long total = CountAllocations(call);
  ASSERT_EQ(forge_session_free(out), FORGE_OK);
  EXPECT_GT(total, 5);
  out = nullptr;
  Sweep(total, call, [&](long n) { ASSERT_EQ(out, nullptr) << n; });
  ASSERT_EQ(forge_session_free(out), FORGE_OK);
}

TEST(FfiAllocation, SetSamplingFailsCleanly) {
  const Model m;
  Session session(m, options(8, 0, penalised(1)));
  Session control(m, options(8, 0, penalised(1)));
  ASSERT_EQ(session.prefill({1, 2, 3}), FORGE_OK);
  ASSERT_EQ(control.prefill({1, 2, 3}), FORGE_OK);
  const forge_sampling_t next = penalised(2);
  const auto call = [&] {
    return forge_session_set_sampling(session.handle, &next);
  };
  const long total = CountAllocations(call);
  EXPECT_GT(total, 0);
  const forge_sampling_t first = penalised(1);
  ASSERT_EQ(forge_session_set_sampling(session.handle, &first), FORGE_OK);
  Sweep(total, call, [&](long n) {
    // The old parameters and random numbers are still in place.
    ASSERT_EQ(session.sample(), control.sample()) << n;
  });
  ASSERT_EQ(forge_session_set_sampling(control.handle, &next), FORGE_OK);
  EXPECT_EQ(session.draws(), control.draws());
}

TEST(FfiAllocation, CancelCreateFailsCleanly) {
  forge_cancel_t* out = nullptr;
  const auto call = [&] { return forge_cancel_create(&out); };
  const long total = CountAllocations(call);
  ASSERT_EQ(forge_cancel_free(out), FORGE_OK);
  out = nullptr;
  Sweep(total, call, [&](long n) { ASSERT_EQ(out, nullptr) << n; });
  ASSERT_EQ(forge_cancel_free(out), FORGE_OK);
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

}  // namespace
