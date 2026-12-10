cmake_minimum_required(VERSION 3.20)
project(temporary_testing CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Library (shared algorithm/simulation code), entry-point executables, tests
enable_testing()
add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)
