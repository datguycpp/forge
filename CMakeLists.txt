cmake_minimum_required(VERSION 3.24)
project(forge VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FORGE_BUILD_TESTS "Build FORGE tests" ON)
option(FORGE_BUILD_BENCHMARKS "Build FORGE benchmarks (I-4)" ON)
option(FORGE_ENABLE_SANITIZERS "Build with ASan/UBSan in Debug" OFF)

if(FORGE_ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

enable_testing()

# --- Core library (F-2/F-3) -------------------------------------------------
add_library(forge_core STATIC
  core/src/tensor.cpp
  core/src/cpu/allocator.cpp
  core/src/ops/elementwise.cpp
  core/src/ops/embed.cpp
  core/src/ops/rope.cpp
  core/src/ops/softmax_rmsnorm.cpp
  core/src/ops/matmul.cpp
)
target_include_directories(forge_core PUBLIC core/include)
add_library(forge::core ALIAS forge_core)

# --- Models layer (F-11, ADR 0006 §1.6) --------------------------------------
# Architecture-level helpers composed from core ops (causal attention pin).
add_library(forge_models STATIC
  models/src/attention.cpp
  models/src/block.cpp
)
target_include_directories(forge_models PUBLIC models/include)
target_link_libraries(forge_models PUBLIC forge::core)
add_library(forge::models ALIAS forge_models)

# --- FFI boundary (R-2 proof, ADR 0007) ---------------------------------------
# The C ABI translation layer. Static, links the core, consumed by the Rust
# crate in ffi/rust/forge-ffi (cargo-side linkage via FORGE_CORE_LIB_DIR, see
# that crate's build.rs). CI wiring is R-5.
add_library(forge_ffi STATIC ffi/forge_ffi.cpp)
target_include_directories(forge_ffi PUBLIC ffi/include)
target_link_libraries(forge_ffi PUBLIC forge::core)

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
    tests/core/ops_rope_test.cpp
    tests/core/ops_softmax_rmsnorm_test.cpp
    tests/core/shape_test.cpp
    tests/core/tensor_test.cpp
    tests/core/vector_test.cpp
  )
  target_link_libraries(forge_core_tests PRIVATE forge::core GTest::gtest_main)
  target_include_directories(forge_core_tests PRIVATE tests)
  target_compile_definitions(forge_core_tests
    PRIVATE FORGE_VECTORS_DIR="${CMAKE_SOURCE_DIR}/tests/vectors")
  gtest_discover_tests(forge_core_tests)

  # --- Models tests (F-11)
  add_executable(forge_models_tests
    tests/models/attention_test.cpp
    tests/models/block_test.cpp
    tests/models/block_vectors_test.cpp
  )
  target_link_libraries(forge_models_tests PRIVATE forge::models GTest::gtest_main)
  target_include_directories(forge_models_tests PRIVATE tests)
  # Block vector runner (F-13): drives models::block() against the batch.
  target_compile_definitions(forge_models_tests
    PRIVATE FORGE_VECTORS_DIR="${CMAKE_SOURCE_DIR}/tests/vectors")
  gtest_discover_tests(forge_models_tests)

  # --- FFI C ABI tests (R-2, ADR 0007 §3/§7b): plain ctest and sanitizer legs
  add_executable(forge_ffi_tests tests/ffi/ffi_test.cpp)
  target_link_libraries(forge_ffi_tests PRIVATE forge_ffi GTest::gtest_main)
  gtest_discover_tests(forge_ffi_tests)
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

  add_executable(forge_bench lab/ops_bench.cpp)
  target_link_libraries(forge_bench PRIVATE forge::models benchmark::benchmark)
  target_compile_definitions(
    forge_bench PRIVATE
    FORGE_GIT_SHA="${FORGE_GIT_SHA}"
    FORGE_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    FORGE_BUILD_TYPE="${FORGE_BUILD_TYPE}"
    FORGE_BUILD_FLAGS="${FORGE_BUILD_FLAGS}"
  )
endif()

# core/ models/ formats/ runtime/ accelerators/ server/ lab/ tests/
