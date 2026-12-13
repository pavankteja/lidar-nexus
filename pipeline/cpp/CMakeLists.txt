cmake_minimum_required(VERSION 3.18)
project(nexus_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use CMake's modern FindPython instead of pybind11's deprecated FindPythonLibs.
# FindPython honours the active interpreter / venv and the -DPython_EXECUTABLE
# hint, so it picks up matching dev headers. The legacy path guesses the default
# `python3` (e.g. 3.10 on the CUDA Docker base, where we actually build against
# 3.12) and aims pybind11::module at a non-existent /usr/include/pythonX.Y,
# breaking the build. Must be set before find_package(pybind11).
set(PYBIND11_FINDPYTHON ON)

# pybind11 is fetched if not installed (pip install pybind11 also works).
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.12.0
  )
  FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(nexus_cpp bindings.cpp preprocess.cpp)

if(MSVC)
  target_compile_options(nexus_cpp PRIVATE /O2 /W4)
else()
  target_compile_options(nexus_cpp PRIVATE -O3 -Wall -Wextra)
endif()

# MinGW: statically link the GCC runtime so the .pyd has no DLL dependencies
# outside the Python process.
if(MINGW)
  target_link_options(nexus_cpp PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

# Drop the built module next to the Python package so `import nexus_cpp` works
# when running from the repo root.
set_target_properties(nexus_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../..
)
