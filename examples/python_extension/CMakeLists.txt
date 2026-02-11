# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(CATLASS_SHARED_LIB_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../shared_lib)
set(CATLASS_SHARED_LIB_INCLUDE_DIR ${CATLASS_SHARED_LIB_SRC_DIR}/include)
set(CATLASS_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/../../include)

if(NOT BUILD_PYBIND AND NOT BUILD_TORCH_LIB)
    message("NOT build python extension, skip python related dependencies check.")
    return()
endif()

if(NOT DEFINED Python3_EXECUTABLE)
    message(WARNING "Python3_EXECUTABLE is not defined, using default python3")
else()
    message("Using python: ${Python3_EXECUTABLE}")
endif()

find_package(Python3 COMPONENTS Interpreter Development)

# 获取 Python site-packages 路径
if(NOT DEFINED Python3_SITELIB)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import site; print(site.getsitepackages()[0] if site.getsitepackages() else '')"
        OUTPUT_VARIABLE PYTHON_SITELIB
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(Python3_SITELIB ${PYTHON_SITELIB})
    message(STATUS "Python3_SITELIB: ${Python3_SITELIB}")
endif()

# 获取 torch_npu 路径
# 首先尝试通过 Python 导入获取路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch_npu; import os; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

# 如果 Python 导入失败，尝试直接检查文件系统
if(NOT TORCH_NPU_PATH OR NOT EXISTS "${TORCH_NPU_PATH}")
    set(TORCH_NPU_FALLBACK_PATH "${Python3_SITELIB}/torch_npu")
    if(EXISTS "${TORCH_NPU_FALLBACK_PATH}")
        set(TORCH_NPU_PATH "${TORCH_NPU_FALLBACK_PATH}")
        message(STATUS "Found torch_npu via filesystem: ${TORCH_NPU_PATH}")
    endif()
endif()

if(TORCH_NPU_PATH AND EXISTS "${TORCH_NPU_PATH}")
    set(TORCH_NPU_INCLUDE_DIR "${TORCH_NPU_PATH}/include")
    set(TORCH_NPU_LIB_DIR "${TORCH_NPU_PATH}/lib")
    message(STATUS "Using torch_npu at: ${TORCH_NPU_PATH}")
    message(STATUS "torch_npu include: ${TORCH_NPU_INCLUDE_DIR}")
    message(STATUS "torch_npu lib: ${TORCH_NPU_LIB_DIR}")
    
    # 验证关键头文件是否存在
    if(NOT EXISTS "${TORCH_NPU_INCLUDE_DIR}/torch_npu/csrc/core/npu/DeviceUtils.h")
        message(WARNING "torch_npu header file not found at expected location: ${TORCH_NPU_INCLUDE_DIR}/torch_npu/csrc/core/npu/DeviceUtils.h")
    endif()
else()
    message(FATAL_ERROR "Could not find torch_npu installation. Please ensure torch_npu is installed.")
endif()

list(APPEND CMAKE_PREFIX_PATH "${Python3_SITELIB}")

# 设置 Torch_DIR
if(NOT DEFINED Torch_DIR)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'share', 'cmake', 'Torch'))"
        OUTPUT_VARIABLE TORCH_CMAKE_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(EXISTS "${TORCH_CMAKE_PATH}")
        set(Torch_DIR "${TORCH_CMAKE_PATH}")
        message(STATUS "Found Torch CMake config at: ${Torch_DIR}")
    endif()
endif()

find_package(pybind11 REQUIRED)
find_package(Torch REQUIRED)

include_directories(${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIR}
    ${ASCEND_HOME_PATH}/include
    ${CATLASS_SHARED_LIB_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include)

link_directories(${ASCEND_HOME_PATH}/lib64
    ${CMAKE_BINARY_DIR}
    ${TORCH_NPU_LIB_DIR})

link_libraries(catlass_kernel_static "${TORCH_LIBRARIES}" torch_npu tiling_api)

file(GLOB WRAPPER_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/wrapper/*.cpp)
add_library(catlass_kernel_wrapper OBJECT ${WRAPPER_SOURCES})
target_compile_options(catlass_kernel_wrapper PRIVATE -fPIC)

if(BUILD_PYBIND)
    set(PYBIND_BINDINGS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/pybind_bindings.cpp)
    pybind11_add_module(_C
        SHARED ${PYBIND_BINDINGS_SRC} $<TARGET_OBJECTS:catlass_kernel_wrapper>)
    install(TARGETS _C DESTINATION .)
endif()

if(BUILD_TORCH_LIB)
    set(TORCH_BINDINGS_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/bindings/torch_bindings.cpp)
    add_library(catlass_torch
        SHARED ${TORCH_BINDINGS_SRC} $<TARGET_OBJECTS:catlass_kernel_wrapper>)
    install(TARGETS catlass_torch DESTINATION . COMPONENT catlass_torch)
endif()
