add_executable(main main.cpp)

target_link_libraries(main PRIVATE proto)

target_include_directories(main PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

# Jolt sphere-complex + dynamic add/remove test with realtime visualization
add_executable(sphere_complex_demo sphere_complex_demo.cpp)

target_link_libraries(sphere_complex_demo PRIVATE viz)

# Interactive GPU Poisson disk sampling: click chunks to clear + resample them
find_package(glfw3 CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(poisson_demo poisson_demo.cpp)

target_link_libraries(poisson_demo PRIVATE poisson glfw OpenGL::GL)

# 2D VoroMesh of a heart: canvas + VoroLoss optimisation on a Jolt job pool.
# voromesh_editor is the GL-free part (the edit pipeline, diagnostics and the
# scripted edits), shared by the demo and the tests.
add_library(voromesh_editor
    voromesh_demo/editor.cpp
    voromesh_demo/diagnostics.cpp
    voromesh_demo/script.cpp
)

target_include_directories(voromesh_editor PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(voromesh_editor PUBLIC voromesh poisson_cpu)

find_path(STB_INCLUDE_DIRS "stb_image_write.h")

add_executable(voromesh_demo voromesh_demo.cpp voromesh_demo/render.cpp)

target_include_directories(voromesh_demo PRIVATE ${STB_INCLUDE_DIRS})

find_package(Jolt CONFIG REQUIRED)

target_link_libraries(voromesh_demo PRIVATE voromesh_editor glfw OpenGL::GL Jolt::Jolt)
