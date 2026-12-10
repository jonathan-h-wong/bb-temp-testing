# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(Jolt CONFIG REQUIRED)

# ---------------------------------------------------------------------------
# proto – simulation stub
# ---------------------------------------------------------------------------
add_library(proto proto/sim.cpp)

target_include_directories(proto
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(proto PUBLIC Jolt::Jolt)

if(MSVC)
    target_compile_options(proto PRIVATE /W3 /MP /diagnostics:caret)
else()
    target_compile_options(proto PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# viz – realtime Jolt debug-draw viewer (GLFW + legacy OpenGL)
# ---------------------------------------------------------------------------
find_package(glfw3 CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_library(viz viz/viewer.cpp)

target_include_directories(viz
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(viz
    PUBLIC
        Jolt::Jolt
        glfw
        OpenGL::GL
)

if(MSVC)
    target_compile_options(viz PRIVATE /W3 /MP)
else()
    target_compile_options(viz PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# poisson – Poisson disk sampling (grid-based dart throwing, resample by region)
# ---------------------------------------------------------------------------
add_library(poisson poisson/poisson_disk.cpp)

target_include_directories(poisson
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(poisson PRIVATE /W3)
endif()

# ---------------------------------------------------------------------------
# voromesh – 2D VoroMesh: canvas + optimiser/extraction (CPU, optional
# parallelism through voromesh::Executor)
# ---------------------------------------------------------------------------
add_library(voromesh
    voromesh/shape2d.cpp
    voromesh/canvas.cpp
    voromesh/uniform_grid.cpp
    voromesh/voro_optimizer_inputs.cpp
    voromesh/voro_optimizer_schedule.cpp
    voromesh/voro_optimizer_extract.cpp
    voromesh/components.cpp
)

target_include_directories(voromesh
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(voromesh PRIVATE /W3 /MP)
endif()
