cmake_minimum_required(VERSION 3.20)
project(irodori-cpu VERSION 0.1.7 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
include(CheckCXXCompilerFlag)
find_package(Threads REQUIRED)
configure_file(tools/version.h.in ${CMAKE_BINARY_DIR}/generated/version.h)
# What `update` trusts and where it looks, compiled in; a rehearsal of the release steps builds with others.
set(IRODORI_RELEASE_KEYS ${CMAKE_SOURCE_DIR}/tools/release-keys.pub CACHE FILEPATH "Public keys releases are signed with")
set(IRODORI_RELEASE_REPOSITORY nyosegawa/irodori-cpu CACHE STRING "GitHub repository releases come from")
file(READ ${IRODORI_RELEASE_KEYS} IRODORI_RELEASE_KEYS_TEXT)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${IRODORI_RELEASE_KEYS})
configure_file(tools/release-keys.h.in ${CMAKE_BINARY_DIR}/generated/release-keys.h @ONLY)
# A release runs on any Linux with the glibc it was built against or later, without the compiler's libraries.
option(IRODORI_STATIC_RUNTIME "Link libstdc++ and libgcc statically" OFF)

add_library(irodori STATIC
    src/gguf.cpp
    src/codec.cpp
    src/dit.cpp
    src/linear.cpp
    src/speaker.cpp
    src/duration.cpp
    src/unicode.cpp
    src/text-normalizer.cpp
    src/tokenizer.cpp
    src/text-encoder.cpp
    src/sampler.cpp
    src/options.cpp
    src/synthesizer.cpp
    src/json.cpp
    src/stages.cpp
    src/wav.cpp
    src/resample.cpp
    src/loudness.cpp
    src/encoder.cpp
    src/voice-file.cpp
    src/parallel.cpp
    src/kernels/dispatch.cpp
    src/kernels/plain.cpp
)
# Only the ISA's own files are built for it; the rest runs on any CPU of the architecture.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(AVX512_SOURCES src/kernels/avx512.cpp src/kernels/avx512-products.cpp src/kernels/avx512-codec.cpp src/kernels/avx512-pack.cpp)
    target_sources(irodori PRIVATE ${AVX512_SOURCES})
    set_source_files_properties(${AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni;-mfma")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        check_cxx_compiler_flag("-mamx-tile" IRODORI_HAVE_AMX_TILE)
        check_cxx_compiler_flag("-mamx-int8" IRODORI_HAVE_AMX_INT8)
        check_cxx_compiler_flag("-mamx-bf16" IRODORI_HAVE_AMX_BF16)
        if(IRODORI_HAVE_AMX_TILE AND IRODORI_HAVE_AMX_INT8 AND IRODORI_HAVE_AMX_BF16)
            set(AMX_SOURCES src/kernels/amx/pack.cpp src/kernels/amx/products.cpp)
            target_sources(irodori PRIVATE ${AMX_SOURCES})
            set_source_files_properties(${AMX_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni;-mfma;-mamx-tile;-mamx-int8;-mamx-bf16")
            target_compile_definitions(irodori PRIVATE IRODORI_HAVE_AMX)
        endif()
    endif()
endif()
target_include_directories(irodori PUBLIC src)
target_compile_options(irodori PRIVATE -Wall -Wextra)
target_link_libraries(irodori PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_executable(peak bench/peak.cpp)
    target_link_libraries(peak PRIVATE Threads::Threads)
    if(IRODORI_HAVE_AMX_TILE AND IRODORI_HAVE_AMX_INT8 AND IRODORI_HAVE_AMX_BF16 AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(peak PRIVATE IRODORI_HAVE_AMX)
    endif()
endif()

add_executable(attention-bench bench/attention.cpp)
target_link_libraries(attention-bench PRIVATE irodori)

add_executable(stage-profile bench/stage-profile.cpp)
target_link_libraries(stage-profile PRIVATE irodori)

# What `update` checks a release with, and its tests.
add_library(irodori-release STATIC tools/release.cpp tools/signature.cpp tools/p256.cpp tools/sha256.cpp tools/sha512.cpp tools/process.cpp)
target_include_directories(irodori-release PUBLIC tools)
target_compile_options(irodori-release PRIVATE -Wall -Wextra)

add_executable(irodori-cpu tools/main.cpp tools/serve.cpp tools/models.cpp tools/voice.cpp tools/update.cpp)
target_include_directories(irodori-cpu PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(irodori-cpu PRIVATE irodori irodori-release)
if(IRODORI_STATIC_RUNTIME)
    target_link_options(irodori-cpu PRIVATE -static-libstdc++ -static-libgcc)
endif()

add_executable(gguf-dump tools/gguf-dump.cpp)
target_link_libraries(gguf-dump PRIVATE irodori)

add_executable(codec-check tests/codec-check.cpp)
target_link_libraries(codec-check PRIVATE irodori)

add_executable(dit-check tests/dit-check.cpp)
target_link_libraries(dit-check PRIVATE irodori)

add_executable(text-check tests/text-check.cpp)
target_link_libraries(text-check PRIVATE irodori)

add_executable(voice-check tests/voice-check.cpp)
target_link_libraries(voice-check PRIVATE irodori)

add_executable(kernels-check tests/kernels-check.cpp)
target_link_libraries(kernels-check PRIVATE irodori)

add_executable(synthesis-check tests/synthesis-check.cpp)
target_link_libraries(synthesis-check PRIVATE irodori)

add_executable(encoder-check tests/encoder-check.cpp)
target_link_libraries(encoder-check PRIVATE irodori)

add_executable(signature-check tests/signature-check.cpp)
target_link_libraries(signature-check PRIVATE irodori-release)

add_executable(update-check tests/update-check.cpp)
target_link_libraries(update-check PRIVATE irodori-release)
