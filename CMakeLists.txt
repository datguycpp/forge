cmake_minimum_required(VERSION 3.24)
project(forge VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FORGE_BUILD_TESTS "Build FORGE tests" ON)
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
  core/src/ops/softmax_rmsnorm.cpp
  core/src/ops/matmul.cpp
)
target_include_directories(forge_core PUBLIC core/include)
add_library(forge::core ALIAS forge_core)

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
    tests/core/ops_matmul_test.cpp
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
endif()

# core/ models/ formats/ runtime/ accelerators/ server/ lab/ tests/
