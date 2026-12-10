# ---------------------------------------------------------------------------
# voromesh_tests – headless checks of the voromesh library and the demo's
# edit pipeline (see voromesh_tests.cpp). Run with:
#   ctest --test-dir build -C Release --output-on-failure
# ---------------------------------------------------------------------------
find_package(Jolt CONFIG REQUIRED)

add_executable(voromesh_tests voromesh_tests.cpp)

target_link_libraries(voromesh_tests PRIVATE voromesh_editor Jolt::Jolt)

if(MSVC)
    target_compile_options(voromesh_tests PRIVATE /W3)
endif()

add_test(NAME voromesh_tests COMMAND voromesh_tests)
