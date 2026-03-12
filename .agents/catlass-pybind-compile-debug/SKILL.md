---
name: catlass-operator-compile-debug
description: 编译调试。排查算子代码编译过程中出现的语法错误、依赖缺失、版本不兼容等问题，定位错误根源并给出解决方案，确保代码顺利编译通过。在算子编译失败或需要定位构建问题时使用。
---

# catlass 算子编译调试

## 编译步骤

- 使用 `bash scripts/build.sh python_extension` 编译 pybind 扩展（仅需编译 pybind 扩展即可）。
- 若 CMake 报错找不到 pybind11 或 Torch，需传入对应路径（见下方「常见 CMake 问题」）；也可使用本 skill 下 **scripts/build_python_extension.sh** 自动注入路径后调用 `scripts/build.sh`。
- 编译产物为 wheel 包，安装：`pip install torch_catlass-xxxxx.whl`（具体包名以 output/python_extension 下生成的为准）。

编译环境与项目根目录 README 相同，需具备：`pybind11`、`gcc`（9.0+）、`torch`（建议 2.1+）、`torch-npu`（与 torch、CANN 配套）。

## 常见 CMake 问题

| 现象 | 处理 |
|------|------|
| `find_package(pybind11)` 失败 | 传 `-Dpybind11_DIR=<path>`，其中 path 可用 `python3 -c "import pybind11; print(pybind11.get_cmake_dir())"` 得到。 |
| `find_package(Torch)` 失败 | 传 `-DCMAKE_PREFIX_PATH=<path>`，其中 path 可用 `python3 -c "import torch; print(torch.utils.cmake_prefix_path)"` 得到。 |
| `torch_npu/csrc/.../DeviceUtils.h` 找不到 | `examples/python_extension/CMakeLists.txt` 已含 fallback：用当前 Python 解释器查询 torch_npu 的 include/lib 路径；若仍失败，确认已安装 torch_npu 且与当前 `Python3_EXECUTABLE` 一致。 |

**推荐完整命令示例**（在项目根目录执行）：

```bash
bash scripts/build.sh \
  -Dpybind11_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())") \
  -DCMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)") \
  python_extension
```

需要先清理再编时加 `--clean`。获取上述 -D 参数可执行本 skill 下 **scripts/get_python_extension_cmake_options.sh**，会输出 `CATLASS_PYEXT_CMAKE_OPTS`；若用 `scripts/build.sh` 则需 `export CATLASS_CMAKE_OPTIONS="$CATLASS_PYEXT_CMAKE_OPTS"` 后再执行，或直接使用 **scripts/build_python_extension.sh** 自动注入并调用 build.sh。

## 调试方法

- 排查语法错误、依赖缺失、版本不兼容等问题
- 定位错误根源并给出解决方案
- 构建失败时按任务流约定进行重试和记录

## 常见问题

- 环境未就绪导致 CMake/Torch 找不到 → 先完成环境配置，或使用上述 -D 参数
- 未在正确目录或未使用 `scripts/build.sh python_extension` → 严格按上述编译步骤执行
