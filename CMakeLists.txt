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

# Test framework and per-subsystem targets are added as code lands.
# core/ models/ formats/ runtime/ accelerators/ server/ lab/ tests/
