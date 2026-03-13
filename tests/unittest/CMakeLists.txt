

add_compile_options($<$<COMPILE_LANGUAGE:ASCEND>:--cce-aicore-arch=dav-c220>)
add_compile_options(-g -O0)
add_compile_definitions(TILING_KEY_VAR CATLASS_ARCH=2201)
add_executable(catlass_unittest catlass_unittest.cpp)

# target_compile_options(catlass_unittest PRIVATE -fprofile-instr-generate -fcoverage-mapping)
file(GLOB_RECURSE CATLASS_UNITTEST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# 只对非tla目录下的cpp文件设置ASCEND语言
foreach(CATLASS_UNITTEST_SRC ${CATLASS_UNITTEST_SRCS})
    if(NOT CATLASS_UNITTEST_SRC MATCHES "/tla/")
        set_source_files_properties(${CATLASS_UNITTEST_SRC} PROPERTIES LANGUAGE ASCEND)
    endif()
endforeach()


target_sources(catlass_unittest PRIVATE ${CATLASS_UNITTEST_SRCS})

target_include_directories(catlass_unittest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
    ${CATLASS_INCLUDE_DIR}
    ${CATLASS_UTILS_INCLUDE_DIR}
)

target_link_libraries(catlass_unittest PRIVATE gtest gtest_main m ascendcl)
