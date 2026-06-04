# AI Surrogate module (Python-backed, no LibTorch dependency)
add_library(ai STATIC Surrogate.cpp)
message(STATUS "AI surrogate enabled (Python-backed).")
