cmake_minimum_required(VERSION 3.24)
project(forge VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FORGE_BUILD_TESTS "Build FORGE tests" ON)
option(FORGE_BUILD_BENCHMARKS "Build FORGE benchmarks (I-4)" ON)
option(FORGE_ENABLE_SANITIZERS "Build with ASan/UBSan in Debug" OFF)
option(FORGE_ENABLE_TSAN "Build with ThreadSanitizer (not with ASan)" OFF)

if(FORGE_ENABLE_SANITIZERS)
  # Without no-sanitize-recover, UBSan prints a report and the test still passes.
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all
    -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(FORGE_ENABLE_TSAN)
  if(FORGE_ENABLE_SANITIZERS)
    message(FATAL_ERROR
      "FORGE_ENABLE_TSAN and FORGE_ENABLE_SANITIZERS exclude each other")
  endif()
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
endif()

enable_testing()

# --- Core library (F-2/F-3) -------------------------------------------------
add_library(forge_core STATIC
  core/src/quant.cpp
  core/src/tensor.cpp
  core/src/cpu/allocator.cpp
  core/src/ops/elementwise.cpp
  core/src/ops/embed.cpp
  core/src/ops/rope.cpp
  core/src/ops/softmax_rmsnorm.cpp
  core/src/ops/matmul.cpp
  core/src/cpu/matmul_dispatch.cpp
  core/src/cpu/matmul_neon.cpp
  core/src/cpu/matmul_portable.cpp
  core/src/cpu/matmul_sme2.cpp
  core/src/cpu/matmul_x86.cpp
  core/src/cpu/quant_dispatch.cpp
  core/src/cpu/quant_neon.cpp
  core/src/cpu/quant_portable.cpp
  core/src/cpu/quant_sme2.cpp
  core/src/cpu/quant_x86.cpp
  core/src/cpu/thread_pool.cpp
  core/src/cpu/vecmath.cpp
)
target_include_directories(forge_core PUBLIC core/include)
find_package(Threads REQUIRED)
target_link_libraries(forge_core PUBLIC Threads::Threads)

# matmul's two roundings are both spelled out in the source (fma, or multiply
# then add); the compiler must not turn one into the other (ADR 0009).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(
    core/src/quant.cpp
    core/src/ops/matmul.cpp
    core/src/cpu/matmul_neon.cpp
    core/src/cpu/matmul_portable.cpp
    core/src/cpu/matmul_x86.cpp
    core/src/cpu/quant_dispatch.cpp
    core/src/cpu/quant_neon.cpp
    core/src/cpu/quant_portable.cpp
    core/src/cpu/quant_sme2.cpp
    core/src/cpu/quant_x86.cpp
    core/src/cpu/vecmath.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# SME2 (arm64): built when the compiler can compile and link it, selected at
# run time by feature detection. OFF builds the arm64 library without it.
option(FORGE_ENABLE_SME2 "Build the SME2 matmul kernel if the compiler can" ON)
if(NOT FORGE_ENABLE_SME2)
  unset(FORGE_COMPILER_HAS_SME2 CACHE)
else()
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("
    #if defined(__aarch64__)
    #include <arm_sme.h>
    __attribute__((target(\"sme2\"))) __arm_locally_streaming
    void probe(const float* p, float* q, const int8_t* x, const uint8_t* u,
               const uint32_t* lut) __arm_inout(\"za\") __arm_out(\"zt0\") {
      const svcount_t pn = svwhilelt_c32(int64_t{0}, int64_t{16}, 4);
      svzero_za();
      svld1_hor_za32(0, 0, svptrue_b32(), p);
      svmopa_za32_f32_m(0, svptrue_b32(), svptrue_b32(), svld1_f32(svptrue_b32(), p),
                        svld1_f32(svptrue_b32(), p));
      svmla_single_za32_f32_vg1x4(0, svld1_f32_x4(pn, p), svdup_n_f32(1.0f));
      svst1_f32_x4(pn, q, svread_za32_f32_vg1x4(0));
      svldr_zt(0, lut);
      const svint8x2_t lu = svluti4_lane_zt_s8_x2(0, svld1_u8(svptrue_b8(), u), 0);
      svdot_lane_za32_s8_vg1x4(0, svld1_s8_x4(svptrue_c8(), x),
                               svld1rq_s8(svptrue_b8(), x), 0);
      svmopa_za32_s8_m(0, svptrue_b8(), svptrue_b8(),
                       svld1_s8(svptrue_b8(), x), svget2(lu, 0));
      const svuint16x2_t z =
          svzip_u16_x2(svcreate2(svdup_n_u16(0), svdup_n_u16(0)));
      svst1_f32(svptrue_b32(), q, svreinterpret_f32(svget2(z, 0)));
    }
    int main() {
      float a[256] = {};
      int8_t x[256] = {};
      uint8_t u[64] = {};
      uint32_t lut[16] = {};
      if (a[0] != 0) {
        reinterpret_cast<void (*)(const float*, float*, const int8_t*,
                                  const uint8_t*, const uint32_t*)>(&probe)(
            a, a, x, u, lut);
      }
    }
    #else
    int main() {}
    #endif
    " FORGE_COMPILER_HAS_SME2)
  if(FORGE_COMPILER_HAS_SME2)
    target_compile_definitions(forge_core PRIVATE FORGE_HAVE_SME2)
  endif()
endif()
# The check spells the target the Clang way, so GCC builds without SME2. It
# also passes, as an empty program, where the target is not arm64 and the
# kernel's code is preprocessed away: the message asks for the target too.
set(forge_target_archs "${CMAKE_OSX_ARCHITECTURES}")
if(NOT forge_target_archs)
  set(forge_target_archs "${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(FORGE_COMPILER_HAS_SME2 AND forge_target_archs MATCHES "arm64|aarch64|ARM64")
  message(STATUS "FORGE SME2 matmul kernel: built")
else()
  message(STATUS "FORGE SME2 matmul kernel: not built")
endif()
add_library(forge::core ALIAS forge_core)

# --- Models layer (F-11, ADR 0006 §1.6) --------------------------------------
# Architecture-level helpers composed from core ops (causal attention pin).
add_library(forge_models STATIC
  models/src/attention.cpp
  models/src/block.cpp
  # F-16: assembled decoder (ADR 0010).
  models/src/decoder.cpp
)
target_include_directories(forge_models PUBLIC models/include)
target_link_libraries(forge_models PUBLIC forge::core)
add_library(forge::models ALIAS forge_models)

# --- KV cache and cached decoder (F-22, ADR 0016) ----------------------------
target_sources(forge_models PRIVATE
  models/src/kv_cache.cpp
  models/src/cached_decoder.cpp
  models/src/cpu_runner.cpp
  models/src/weight_type.cpp
)
# core/src/raw_ops.hpp: the ops on raw pointers, internal to the two libraries.
target_include_directories(forge_models PRIVATE core/src)
# The staged rounding of these two files must not be contracted.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(
    core/src/ops/elementwise.cpp
    core/src/ops/rope.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

# --- FFI boundary (ADR 0007, ADR 0017) ----------------------------------------
# The C ABI translation layer. Static, consumed by the Rust crate in
# ffi/rust/forge-ffi (cargo-side linkage via FORGE_CORE_LIB_DIR; its build.rs
# lists this library and everything it links).
add_library(forge_ffi STATIC ffi/forge_ffi.cpp)
target_include_directories(forge_ffi PUBLIC ffi/include)
target_link_libraries(forge_ffi PUBLIC forge::accelerators)

# --- Tests (I-2) ------------------------------------------------------------
if(FORGE_BUILD_TESTS)
  include(FetchContent)
  # Pinned tag, never a moving ref: reproducible CI. Bump deliberately.
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.17.0
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(forge_platform_test tests/platform_test.cpp)
  target_link_libraries(forge_platform_test PRIVATE GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(forge_platform_test)

  # --- Core tests (F-2/F-3)
  add_executable(forge_core_tests
    tests/core/allocator_test.cpp
    tests/core/dtype_test.cpp
    tests/core/fixtures_test.cpp
    tests/core/ops_elementwise_test.cpp
    tests/core/ops_embed_test.cpp
    tests/core/ops_scale_test.cpp
    tests/core/ops_swiglu_test.cpp
    tests/core/ops_matmul_test.cpp
    tests/core/ops_matmul_kernels_test.cpp
    tests/core/ops_matmul_bf16_test.cpp
    tests/core/ops_rope_test.cpp
    tests/core/ops_softmax_rmsnorm_test.cpp
    tests/core/ops_special_values_test.cpp
    tests/core/ops_vecmath_test.cpp
    tests/core/quant_kernels_test.cpp
    tests/core/quant_test.cpp
    tests/core/shape_test.cpp
    tests/core/tensor_test.cpp
    tests/core/vector_test.cpp
  )
  target_link_libraries(forge_core_tests PRIVATE forge::core GTest::gtest_main)
  # core/src: the internal kernel list, so tests cover every path (ADR 0009).
  target_include_directories(forge_core_tests PRIVATE tests core/src)
  target_compile_definitions(forge_core_tests
    PRIVATE FORGE_VECTORS_DIR="${CMAKE_SOURCE_DIR}/tests/vectors")
  # This file writes out the documented rmsnorm arithmetic as its reference, so
  # it needs the kernels' rule: GCC fuses across statements by default.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(
      tests/core/ops_vecmath_test.cpp
      tests/core/quant_kernels_test.cpp
      tests/core/quant_test.cpp
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  gtest_discover_tests(forge_core_tests)

  # --- Models tests (F-11)
  add_executable(forge_models_tests
    tests/models/attention_test.cpp
    tests/models/block_test.cpp
    tests/models/block_vectors_test.cpp
    # F-16: assembled decoder.
    tests/models/decoder_test.cpp
    tests/models/decoder_e2e_test.cpp
    tests/models/decoder_vectors_test.cpp
  )
  target_link_libraries(forge_models_tests PRIVATE forge::models GTest::gtest_main)
  # core/src: the decoder tests' reference picks exp kernels (ADR 0010).
  target_include_directories(forge_models_tests PRIVATE tests core/src)
  # The decoder's reference repeats the kernels' arithmetic in the test files.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(tests/models/decoder_test.cpp
      tests/models/decoder_e2e_test.cpp
      tests/models/decoder_vectors_test.cpp
      tests/models/block_vectors_test.cpp
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  # Block vector runner (F-13): drives models::block() against the batch.
  target_compile_definitions(forge_models_tests
    PRIVATE FORGE_VECTORS_DIR="${CMAKE_SOURCE_DIR}/tests/vectors")
  gtest_discover_tests(forge_models_tests)

  # --- FFI C ABI tests (ADR 0007, ADR 0017): plain ctest and sanitizer legs
  add_executable(forge_ffi_tests tests/ffi/ffi_test.cpp)
  target_link_libraries(forge_ffi_tests PRIVATE forge_ffi GTest::gtest_main)
  target_compile_definitions(forge_ffi_tests
    PRIVATE FORGE_TINY_MODEL_DIR="${CMAKE_SOURCE_DIR}/tests/data/tiny_model")
  gtest_discover_tests(forge_ffi_tests)
endif()

# --- Sampling (F-20, ADR 0013) -----------------------------------------------
# The committed golden bits need one rounding everywhere: no contraction.
target_sources(forge_core PRIVATE core/src/sampling.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(core/src/sampling.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(FORGE_BUILD_TESTS)
  add_executable(forge_sampling_tests
    tests/core/sampling_test.cpp
    tests/core/sampling_alloc_test.cpp
  )
  target_link_libraries(forge_sampling_tests PRIVATE forge::core GTest::gtest_main)
  target_compile_definitions(forge_sampling_tests
    PRIVATE FORGE_SAMPLING_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/sampling")
  # The full-sort reference in this file repeats the sampler's arithmetic.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(tests/core/sampling_test.cpp
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  gtest_discover_tests(forge_sampling_tests)
  # Prints distributions for tools/compare_sampling.py.
  add_executable(forge_sampling_dump tests/core/sampling_dump.cpp)
  target_link_libraries(forge_sampling_dump PRIVATE forge::core)
endif()

# --- Formats (F-17, ADR 0011) ------------------------------------------------
# Readers for untrusted model files.
add_library(forge_formats STATIC
  formats/src/convert.cpp
  formats/src/file.cpp
  formats/src/json.cpp
  formats/src/model_config.cpp
  formats/src/printable.cpp
  formats/src/safetensors.cpp
  formats/src/tensor_files.cpp
)
target_include_directories(forge_formats PUBLIC formats/include)
# Shape and Dim only (forge/shape.hpp).
target_link_libraries(forge_formats PUBLIC forge::core)
add_library(forge::formats ALIAS forge_formats)

if(FORGE_BUILD_TESTS)
  add_executable(forge_formats_tests
    tests/formats/convert_test.cpp
    tests/formats/json_test.cpp
    tests/formats/model_config_test.cpp
    tests/formats/printable_test.cpp
    tests/formats/real_model_test.cpp
    tests/formats/safetensors_test.cpp
    tests/formats/tensor_files_test.cpp
  )
  target_link_libraries(forge_formats_tests
    PRIVATE forge::formats GTest::gtest_main)
  gtest_discover_tests(forge_formats_tests)
endif()

# --- Text (F-18, ADR 0012) ---------------------------------------------------
# Tokenizer. text/src/unicode_tables.inc is generated by
# tools/gen_unicode_tables.py.
add_library(forge_text STATIC
  text/src/bpe.cpp
  text/src/pretokenize.cpp
  text/src/tokenizer.cpp
  text/src/unicode.cpp
)
target_include_directories(forge_text PUBLIC text/include)
target_link_libraries(forge_text PUBLIC forge::formats)
add_library(forge::text ALIAS forge_text)

if(FORGE_BUILD_TESTS)
  add_executable(forge_text_tests
    tests/text/bpe_test.cpp
    tests/text/pretokenize_test.cpp
    tests/text/tokenizer_fuzz_test.cpp
    tests/text/tokenizer_test.cpp
    tests/text/unicode_test.cpp
  )
  target_link_libraries(forge_text_tests PRIVATE forge::text GTest::gtest_main)
  # text/src: the pipeline stages have their own tests. tests/: mutate.hpp.
  target_include_directories(forge_text_tests PRIVATE text/src tests)
  target_compile_definitions(forge_text_tests
    PRIVATE FORGE_TOKENIZER_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/tokenizer")
  # Sampled Unicode sweeps and smaller long inputs under ASan (test_util.hpp).
  if(FORGE_ENABLE_SANITIZERS)
    target_compile_definitions(forge_text_tests PRIVATE FORGE_SANITIZED)
  endif()
  gtest_discover_tests(forge_text_tests)

  # Driven by tools/compare_tokenizer.py against the reference library.
  add_executable(forge_tokenizer_cases tests/text/tokenizer_cases.cpp)
  target_link_libraries(forge_tokenizer_cases PRIVATE forge::text)
endif()

# --- Model loading (F-19, ADR 0014) ------------------------------------------
target_sources(forge_models PRIVATE models/src/loader.cpp)
target_link_libraries(forge_models PUBLIC forge::formats)
if(FORGE_BUILD_TESTS)
  add_executable(forge_loader_tests
    tests/models/cpu_runner_test.cpp
    tests/models/loader_test.cpp
    tests/models/loader_real_test.cpp
    tests/models/parallel_tasks_test.cpp
  )
  target_link_libraries(forge_loader_tests
    PRIVATE forge::models GTest::gtest_main)
  target_include_directories(forge_loader_tests PRIVATE tests models/src)
  target_compile_definitions(forge_loader_tests
    PRIVATE FORGE_TINY_MODEL_DIR="${CMAKE_SOURCE_DIR}/tests/data/tiny_model")
  gtest_discover_tests(forge_loader_tests)
endif()

# --- Chat template and command-line program (F-21, ADR 0015) -----------------
target_sources(forge_text PRIVATE text/src/chat.cpp)

add_library(forge_cli_core STATIC
  cli/src/app.cpp
  cli/src/generate.cpp
  cli/src/options.cpp
)
target_include_directories(forge_cli_core PUBLIC cli/include)
target_link_libraries(forge_cli_core PUBLIC forge::accelerators forge::text)
target_compile_definitions(forge_cli_core
  PRIVATE FORGE_VERSION="${PROJECT_VERSION}")
add_executable(forge_cli cli/main.cpp)
target_link_libraries(forge_cli PRIVATE forge_cli_core)
set_target_properties(forge_cli PROPERTIES OUTPUT_NAME forge)

if(FORGE_BUILD_TESTS)
  add_executable(forge_cli_tests
    tests/cli/app_test.cpp
    tests/cli/generate_test.cpp
    tests/cli/options_test.cpp
    tests/text/chat_test.cpp
  )
  target_link_libraries(forge_cli_tests
    PRIVATE forge_cli_core GTest::gtest_main)
  target_include_directories(forge_cli_tests PRIVATE tests)
  target_compile_definitions(forge_cli_tests PRIVATE
    FORGE_CLI_EXECUTABLE="$<TARGET_FILE:forge_cli>"
    FORGE_CLI_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/cli"
    FORGE_TOKENIZER_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data/tokenizer"
    FORGE_TINY_MODEL_DIR="${CMAKE_SOURCE_DIR}/tests/data/tiny_model")
  add_dependencies(forge_cli_tests forge_cli)
  gtest_discover_tests(forge_cli_tests)

  # Driven by tools/compare_generation.py against transformers.
  add_executable(forge_chat_cases tests/text/chat_cases.cpp)
  target_link_libraries(forge_chat_cases PRIVATE forge::text)
endif()

# --- KV cache tests (F-22) ---------------------------------------------------
if(FORGE_BUILD_TESTS)
  target_sources(forge_core_tests PRIVATE tests/core/ops_matmul_strided_test.cpp)
  target_sources(forge_models_tests PRIVATE tests/models/cached_decoder_test.cpp)
  target_sources(forge_loader_tests
    PRIVATE tests/models/cached_decoder_real_test.cpp
            tests/models/weight_types_real_test.cpp)
  # The references in these files repeat or compare the kernels' arithmetic.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(tests/models/cached_decoder_test.cpp
      tests/models/cached_decoder_alloc_test.cpp
      tests/core/ops_matmul_strided_test.cpp
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  # Replaces the global allocation functions: a binary of its own.
  add_executable(forge_cached_alloc_tests
    tests/models/cached_decoder_alloc_test.cpp)
  target_link_libraries(forge_cached_alloc_tests
    PRIVATE forge::models GTest::gtest_main)
  # core/src: decoder_reference.hpp picks exp kernels.
  target_include_directories(forge_cached_alloc_tests PRIVATE tests core/src)
  gtest_discover_tests(forge_cached_alloc_tests)
  add_executable(forge_cached_contract_tests
    tests/models/cached_contract_test.cpp)
  target_link_libraries(forge_cached_contract_tests
    PRIVATE forge::models GTest::gtest_main)
  target_compile_definitions(forge_cached_contract_tests
    PRIVATE FORGE_TINY_MODEL_DIR="${CMAKE_SOURCE_DIR}/tests/data/tiny_model")
  gtest_discover_tests(forge_cached_contract_tests)
endif()

# --- Metal backend (ADR 0004) -------------------------------------------------
# On other platforms the same interface is built and reports that there is no
# Metal. The kernels are compiled at run time from the embedded source.
add_library(forge_accelerators STATIC
  accelerators/src/backend.cpp
  accelerators/metal/decoder.cpp
)
target_include_directories(forge_accelerators PUBLIC accelerators/include)
target_link_libraries(forge_accelerators PUBLIC forge::models)
# models/src/rope_tables.hpp: one definition of the RoPE tables.
target_include_directories(forge_accelerators PRIVATE models/src)
if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(forge_metal_kernels
    accelerators/metal/kernels/matmul.metal
    accelerators/metal/kernels/elementwise.metal
    accelerators/metal/kernels/attention.metal
    accelerators/metal/kernels/quant.metal
  )
  set(forge_metal_source "")
  foreach(file ${forge_metal_kernels})
    file(READ ${file} text)
    string(APPEND forge_metal_source "${text}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${file})
  endforeach()
  file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/forge_metal_source.inc
    CONTENT "R\"FORGEMSL(@forge_metal_source@)FORGEMSL\"\n" @ONLY)
  target_sources(forge_accelerators PRIVATE
    accelerators/metal/context.mm
    accelerators/metal/commands.mm
  )
  target_include_directories(forge_accelerators
    PRIVATE ${CMAKE_BINARY_DIR}/generated)
  target_compile_options(forge_accelerators
    PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(forge_accelerators PUBLIC "-framework Foundation"
                                                  "-framework Metal")
else()
  target_sources(forge_accelerators PRIVATE accelerators/metal/unavailable.cpp)
endif()
add_library(forge::accelerators ALIAS forge_accelerators)

# What a weight type costs in quality (F-32): real models, run by hand.
add_executable(forge_quality lab/quality.cpp)
target_link_libraries(forge_quality PRIVATE forge::accelerators forge::text)
# Prints what the GPU can do and tries every kernel; CI runs it.
add_executable(forge_metal_info lab/metal_info.cpp)
target_link_libraries(forge_metal_info PRIVATE forge::accelerators)
target_include_directories(forge_metal_info PRIVATE accelerators/metal)

if(FORGE_BUILD_TESTS)
  add_executable(forge_accelerators_tests
    tests/accelerators/backend_test.cpp
    tests/lab/logit_stats_test.cpp
  )
  target_link_libraries(forge_accelerators_tests
    PRIVATE forge::accelerators GTest::gtest_main)
  gtest_discover_tests(forge_accelerators_tests)

  add_executable(forge_metal_tests
    tests/metal/context_test.cpp
    tests/metal/matmul_test.cpp
    tests/metal/quant_matmul_test.cpp
    tests/metal/tiled_race_test.cpp
    tests/metal/kernels_test.cpp
    tests/metal/attention_test.cpp
    tests/metal/decoder_test.cpp
    tests/metal/decoder_real_test.cpp
  )
  target_link_libraries(forge_metal_tests PRIVATE forge::accelerators GTest::gtest_main)
  target_include_directories(forge_metal_tests PRIVATE tests accelerators/metal)
  target_compile_definitions(forge_metal_tests
    PRIVATE FORGE_TINY_MODEL_DIR="${CMAKE_SOURCE_DIR}/tests/data/tiny_model"
            FORGE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  # A hanging GPU must not hold up a run; the opt-in check takes two minutes.
  gtest_discover_tests(forge_metal_tests PROPERTIES TIMEOUT 600)
endif()

# --- Benchmarks (I-4) --------------------------------------------------------
# M1 baseline: the naive kernels measured as the permanent "before" for
# Phases 5-6. No optimization claims live here (see docs/benchmarks/).
if(FORGE_BUILD_BENCHMARKS)
  include(FetchContent)
  # Pinned tag, never a moving ref: reproducible baselines. Bump deliberately.
  FetchContent_Declare(
    google_benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.10.0
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(google_benchmark)

  # Run header fields (I-4): git SHA, compiler, build type and flags. Host/OS
  # are read at runtime by the benchmark binary.
  set(FORGE_GIT_SHA "unknown")
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      OUTPUT_VARIABLE FORGE_GIT_SHA
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE FORGE_GIT_RESULT
    )
    if(NOT FORGE_GIT_RESULT EQUAL 0)
      set(FORGE_GIT_SHA "unknown")
    endif()
  endif()
  if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" FORGE_BT_UPPER)
    set(FORGE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
    set(FORGE_BUILD_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${FORGE_BT_UPPER}}")
  else()
    set(FORGE_BUILD_TYPE "unset")
    set(FORGE_BUILD_FLAGS "${CMAKE_CXX_FLAGS}")
  endif()
  string(STRIP "${FORGE_BUILD_FLAGS}" FORGE_BUILD_FLAGS)

  # ADR 0003 §2: repeatable matmul row-margin measurement, per kernel.
  add_executable(forge_matmul_margin lab/matmul_margin.cpp)
  target_link_libraries(forge_matmul_margin PRIVATE forge::core)
  target_include_directories(forge_matmul_margin PRIVATE core/src)

  add_executable(forge_exp_accuracy lab/exp_accuracy.cpp)
  target_link_libraries(forge_exp_accuracy PRIVATE forge::core)
  target_include_directories(forge_exp_accuracy PRIVATE core/src)

  add_executable(forge_op_margin lab/op_margin.cpp)
  target_link_libraries(forge_op_margin PRIVATE forge::core)
  target_include_directories(forge_op_margin PRIVATE core/src)

  # I-5: time share of the explicit layout copies in models::block().
  add_executable(forge_layout_copies lab/layout_copies.cpp)
  target_link_libraries(forge_layout_copies PRIVATE forge::models)

  # F-19: FORGE's hidden states and logits, for tools/compare_reference.py.
  add_executable(forge_model_dump lab/model_dump.cpp)
  target_link_libraries(forge_model_dump PRIVATE forge::models)

  add_executable(forge_bench lab/ops_bench.cpp)
  target_link_libraries(forge_bench PRIVATE forge::models benchmark::benchmark)
  target_include_directories(forge_bench PRIVATE core/src)
  # Comparison cases only; the library never links Accelerate (ADR 0009).
  option(FORGE_BENCH_ACCELERATE "Add Accelerate cases to forge_bench" OFF)
  if(FORGE_BENCH_ACCELERATE AND APPLE)
    target_compile_definitions(forge_bench PRIVATE FORGE_BENCH_ACCELERATE
                                                   ACCELERATE_NEW_LAPACK)
    target_link_libraries(forge_bench PRIVATE "-framework Accelerate")
  endif()
  target_compile_definitions(
    forge_bench PRIVATE
    FORGE_GIT_SHA="${FORGE_GIT_SHA}"
    FORGE_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    FORGE_BUILD_TYPE="${FORGE_BUILD_TYPE}"
    FORGE_BUILD_FLAGS="${FORGE_BUILD_FLAGS}"
  )
endif()

# core/ models/ formats/ runtime/ accelerators/ server/ lab/ tests/
