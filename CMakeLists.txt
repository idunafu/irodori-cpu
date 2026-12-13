cmake_minimum_required(VERSION 3.20)
project(irodori-cpu VERSION 0.1.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)
configure_file(tools/version.h.in ${CMAKE_BINARY_DIR}/generated/version.h)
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
    target_sources(irodori PRIVATE src/kernels/avx512.cpp src/kernels/avx512-products.cpp src/kernels/avx512-pack.cpp)
    set_source_files_properties(src/kernels/avx512.cpp src/kernels/avx512-products.cpp src/kernels/avx512-pack.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mavx512vnni;-mfma")
endif()
target_include_directories(irodori PUBLIC src)
target_compile_options(irodori PRIVATE -Wall -Wextra)
target_link_libraries(irodori PUBLIC Threads::Threads)

add_executable(attention-bench bench/attention.cpp)
target_link_libraries(attention-bench PRIVATE irodori)

add_executable(stage-profile bench/stage-profile.cpp)
target_link_libraries(stage-profile PRIVATE irodori)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_executable(peak bench/peak.cpp)
    target_link_libraries(peak PRIVATE Threads::Threads)
endif()

add_executable(irodori-cpu tools/main.cpp tools/serve.cpp tools/models.cpp tools/process.cpp tools/sha256.cpp tools/voice.cpp tools/update.cpp)
target_include_directories(irodori-cpu PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(irodori-cpu PRIVATE irodori)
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
