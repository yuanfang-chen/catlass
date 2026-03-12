---
name: catlass-example-compile
description: Compiles CATLASS examples using the project build script. Use when the user asks to build, compile, or run examples; when helping debug example build failures; or when referring to scripts/build.sh, example targets, or output/bin.
---

# CATLASS 示例编译

## 编译命令

在项目根目录执行：

```bash
bash scripts/build.sh [options] <target>
```

**前置条件**：已设置 `ASCEND_HOME_PATH`（通常通过 `source ${CANN安装路径}/ascend_toolkit/set_env.sh` 完成）。

## Target（必填）

| Target | 说明 |
|--------|------|
| `<example_id>_<name>` | 单个示例，如 `00_basic_matmul`、`104_good_matmul` |
| `catlass_examples` | 编译 examples 下当前架构支持的全部示例 |
| `python_extension` | 编译 pybind 扩展 |
| `torch_library` | 编译 torch 扩展 |
| `mstuner_catlass` | 编译 msTuner（需配合 `-DCATLASS_LIBRARY_KERNELS=<kernel_name>`） |

示例名与 `examples/` 下子目录名一致（如 `43_ascend950_basic_matmul` 仅在有 `CATLASS_ARCH=3510` 时参与构建）。

## 常用选项

| 选项 | 作用 |
|------|------|
| `--clean` | 清理 `build` 与 `output` 后再编译 |
| `--debug` | Debug 模式编译 |
| `-DCATLASS_ARCH=2201` | AtlasA2/A3，默认 2201 |
| `-DCATLASS_ARCH=3510` | Ascend950 |
| `--simulator` | 仿真器模式（不跑真机） |
| `--enable_print` | 启用设备侧 printf |
| `--enable_ascendc_dump` | 启用 AscendC dump 调测 |
| `-D<option>` | 其他传给 CMake 的选项 |

## 产物位置

- 可执行文件：`output/bin/<target>`（如 `output/bin/00_basic_matmul`）
- 运行示例：`cd output/bin && ./<target> [m] [n] [k] [deviceId]`（多数 matmul 类示例用法）

## 成功与失败

- 成功时脚本会打印：`[INFO] Target '<target>' built successfully.`
- 未设置 `ASCEND_HOME_PATH` 会报错并提示先配置环境。

## 单步等价（可选）

不用 `build.sh` 时，可手动：

```bash
mkdir -p build output
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=output
cmake --build build --target <target> -j
cmake --install build --component <target>
```

特殊 target（如 `102_dynamic_optimized_matmul`、`catlass_examples`）会打开额外 CMake 选项（如 `-DCOMPILE_DYNAMIC_OPTIMIZED_MATMUL=ON`），此时以 `scripts/build.sh` 为准。
