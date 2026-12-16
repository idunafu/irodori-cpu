cmake_minimum_required(VERSION 3.20)
project(irodori-cpu VERSION 0.1.8 LANGUAGES CXX)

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
    src/sentences.cpp
    src/speaking.cpp
    src/tokenizer.cpp
    src/text-encoder.cpp
    src/sampler.cpp
    src/options.cpp
    src/synthesizer.cpp
    src/json.cpp
    src/stages.cpp
    src/wav.cpp
    src/audio/opus.cpp
    src/audio/opus-range.cpp
    src/audio/opus-mdct.cpp
    src/audio/opus-energy.cpp
    src/audio/opus-allocation.cpp
    src/audio/opus-pvq.cpp
    src/audio/pcm.cpp
    src/audio/flac.cpp
    src/resample.cpp
    src/loudness.cpp
    src/encoder.cpp
    src/voice-file.cpp
    src/parallel.cpp
    src/cores.cpp
    src/pages.cpp
    src/kernels/dispatch.cpp
    src/kernels/plain.cpp
    src/audio/fft.cpp
    src/audio/mp3-tables.cpp
    src/audio/mp3-huffman-tables.cpp
    src/audio/mp3-huffman.cpp
    src/audio/mp3-filterbank.cpp
    src/audio/mp3-psycho.cpp
    src/audio/mp3-scalefac.cpp
    src/audio/mp3-quant.cpp
    src/audio/mp3.cpp
    src/audio/aac-tables.cpp
    src/audio/aac-huffman-tables.cpp
    src/audio/aac-huffman.cpp
    src/audio/aac-tns.cpp
    src/audio/aac-mdct.cpp
    src/audio/aac-psycho.cpp
    src/audio/aac-quant.cpp
    src/audio/aac.cpp
)
# Only the ISA's own files are built for it; the rest runs on any CPU of the architecture.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(AVX512_FLAGS -mavx512f -mavx512bw -mavx512vl -mfma)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(irodori PRIVATE src/kernels/amx.cpp)
        set_source_files_properties(src/kernels/amx.cpp PROPERTIES COMPILE_OPTIONS "${AVX512_FLAGS};-mamx-tile;-mamx-int8;-mamx-bf16")
    endif()
    set(AVX512_SOURCES src/kernels/avx512.cpp src/kernels/avx512-products.cpp src/kernels/avx512-codec.cpp
        src/kernels/avx512-pack.cpp src/kernels/avx512-spectral.cpp src/kernels/avx512-skx.cpp)
    target_sources(irodori PRIVATE ${AVX512_SOURCES} src/kernels/avx512-vnni.cpp src/kernels/avx512-bf16.cpp)
    set_source_files_properties(${AVX512_SOURCES} PROPERTIES COMPILE_OPTIONS "${AVX512_FLAGS}")
    set_source_files_properties(src/kernels/avx512-vnni.cpp PROPERTIES COMPILE_OPTIONS "${AVX512_FLAGS};-mavx512vnni")
    set_source_files_properties(src/kernels/avx512-bf16.cpp PROPERTIES COMPILE_OPTIONS "${AVX512_FLAGS};-mavx512bf16")
    set(AVX2_FLAGS -mavx2 -mfma -mf16c)
    set(AVX2_SOURCES src/kernels/avx2/avx2.cpp src/kernels/avx2/products.cpp src/kernels/avx2/codec.cpp
        src/kernels/avx2/pack.cpp src/kernels/avx2/spectral.cpp)
    target_sources(irodori PRIVATE ${AVX2_SOURCES})
    set_source_files_properties(${AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "${AVX2_FLAGS}")
    check_cxx_compiler_flag("-mavxvnni" IRODORI_HAVE_AVX_VNNI)
    if(IRODORI_HAVE_AVX_VNNI)
        target_sources(irodori PRIVATE src/kernels/avx2/vnni.cpp)
        set_source_files_properties(src/kernels/avx2/vnni.cpp PROPERTIES COMPILE_OPTIONS "${AVX2_FLAGS};-mavxvnni")
        target_compile_definitions(irodori PRIVATE IRODORI_HAVE_AVX_VNNI)
    endif()
endif()
target_include_directories(irodori PUBLIC src)
target_compile_options(irodori PRIVATE -Wall -Wextra)
target_link_libraries(irodori PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_executable(peak bench/peak.cpp)
    target_link_libraries(peak PRIVATE Threads::Threads)
    if(IRODORI_HAVE_AVX_VNNI)
        target_compile_definitions(peak PRIVATE IRODORI_HAVE_AVX_VNNI)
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

add_executable(irodori-cpu tools/main.cpp tools/serve.cpp tools/models.cpp tools/voice.cpp tools/update.cpp
    tools/http.cpp tools/server.cpp tools/speech-output.cpp)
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

add_executable(sentences-check tests/sentences-check.cpp)
target_link_libraries(sentences-check PRIVATE irodori)
add_executable(parallel-check tests/parallel-check.cpp)
target_link_libraries(parallel-check PRIVATE irodori)

add_executable(stream-encode tests/stream-encode.cpp)
target_link_libraries(stream-encode PRIVATE irodori)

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

add_executable(opus-check tests/opus-check.cpp)
target_link_libraries(opus-check PRIVATE irodori)
add_executable(audio-check tests/audio-check.cpp)
target_link_libraries(audio-check PRIVATE irodori)
