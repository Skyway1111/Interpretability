# bonsai-margins, linked against the llama.cpp that llm/bonsai.sh builds; its exe lands beside llama.dll
cmake_minimum_required(VERSION 3.21)
project(bonsai_margins CXX)
set(LLAMA "" CACHE PATH "the llama.cpp checkout, already built in LLAMA/build")
add_executable(bonsai-margins margins.cpp)
target_compile_features(bonsai-margins PRIVATE cxx_std_17)
target_compile_options(bonsai-margins PRIVATE -arch:AVX2 -openmp)
target_compile_definitions(bonsai-margins PRIVATE LLAMA_SHARED GGML_SHARED)
target_include_directories(bonsai-margins PRIVATE ${LLAMA}/include ${LLAMA}/ggml/include)
target_link_libraries(bonsai-margins PRIVATE ${LLAMA}/build/src/Release/llama.lib ${LLAMA}/build/ggml/src/Release/ggml.lib
                      ${LLAMA}/build/ggml/src/Release/ggml-base.lib)
set_target_properties(bonsai-margins PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE ${LLAMA}/build/bin/Release)
