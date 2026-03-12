#!/usr/bin/env bash
# 输出当前 Python 环境下构建 python_extension 时推荐的 CMake -D 参数
# 用法: eval "$(bash get_python_extension_cmake_options.sh)" 或 粘贴输出到 build 命令前
set -e
PY="${Python3_EXECUTABLE:-python3}"
PYBIND_DIR="$($PY -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || true)"
TORCH_PREFIX="$($PY -c 'import torch; print(torch.utils.cmake_prefix_path)' 2>/dev/null || true)"
if [[ -n "$PYBIND_DIR" ]]; then
  echo "export CATLASS_PYEXT_CMAKE_OPTS=\"-Dpybind11_DIR=$PYBIND_DIR${TORCH_PREFIX:+ -DCMAKE_PREFIX_PATH=$TORCH_PREFIX}\""
else
  echo "# pybind11 not found; install with: pip install pybind11"
  echo "export CATLASS_PYEXT_CMAKE_OPTS=\"\""
fi
