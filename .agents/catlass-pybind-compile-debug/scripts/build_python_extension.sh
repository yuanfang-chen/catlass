#!/usr/bin/env bash
# 在项目根目录执行，用于构建 python_extension；自动注入 pybind11/Torch 的 CMake 路径（若未设置）
# 用法: 从仓库根目录执行: .cursor/skills/catlass-pybind-compile-debug/scripts/build_python_extension.sh [--clean] [其他 build.sh 参数]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# script 位于 .cursor/skills/catlass-pybind-compile-debug/scripts/，上四级为仓库根
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../" && pwd)"
cd "$REPO_ROOT"
if [[ -z "$CATLASS_CMAKE_OPTIONS" ]] && command -v python3 &>/dev/null; then
  PYBIND_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || true)"
  TORCH_PREFIX="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)' 2>/dev/null || true)"
  if [[ -n "$PYBIND_DIR" ]]; then
    export CATLASS_CMAKE_OPTIONS="-Dpybind11_DIR=$PYBIND_DIR -DCMAKE_PREFIX_PATH=$TORCH_PREFIX"
  fi
fi
bash scripts/build.sh "$@"
