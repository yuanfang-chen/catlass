# AGENTS.md - CATLASS 开发指南

## 1. 项目概况

- 本项目是一个基于**昇腾Ascend AI处理器** + **AscendC编程语言** 的算子模板库，专注于GEMM类算子开发。
- 基本信息：
  - 遵循C++17编程标准
  - 提供可复用的模板和基础组件，赋能矩阵乘法算子开发
  - 支持多种NPU架构（当前支持`2201`和`3510`）

## 2. 环境准备

> **提示**：请确保已安装昇腾NPU驱动、固件和CANN Toolkit，并已激活CANN环境。详细环境配置请参考[官方文档](https://www.hiascend.com/document)。

## 3. 行为准则 (Boundaries)

- 对`cpp``hpp``h`修改后，使用`.clang-format`进行格式化。
- 对其他文件的修改暂时不作格式化要求。
- 如果你在沙箱中进行开发，一般不存在驱动相关的环境变量。沙箱中只能进行编译的测试，若需要在NPU上测试，请直接在沙箱外运行。

## 4. 常用命令与流程
### 4.1 编译命令

编译命令格式：**必须从项目根目录**运行命令 `bash scripts/build.sh [options] <target>`

#### 4.1.1 编译选项
- `--clean`: 清理此前编译及输出目录（默认路径分别为`/build`，`/output`）
- `--debug`: 以Debug模式进行编译
- `--msdebug`：使能msDebug工具，用于调试
- `--simulator`：启用仿真器模式，该选项启用后将不在实际NPU上执行
- `--enable_profiling`：使能Profiling工具，用于性能调优
- `--enable_print`：启用编译器的打印功能，用于调试
- `--enable_ascendc_dump`：启用`AscendC`相关算子调测API
- `-DCATLASS_ARCH`：指明NPU架构，当前支持`2201`和`3510`
- `-D<option>`：给CMake传递其他的编译选项

#### 4.1.2 编译目标
- 特定样例名：如`00_basic_matmul`，编译单个示例
- `catlass_examples`：对当前仓样例进行全量编译
- `python_extension`：编译pybind扩展，用于Python调用
- `torch_library`：编译torch扩展，用于PyTorch集成
- `mstuner_catlass`：编译msTuner_CATLASS工具，用于性能调优

#### 4.1.3 编译示例
- 编译单个示例：`bash scripts/build.sh 00_basic_matmul`
- 清理并编译：`bash scripts/build.sh --clean 00_basic_matmul`
- 指定NPU架构编译：`bash scripts/build.sh -DCATLASS_ARCH=2201 00_basic_matmul`
- 全量编译样例：`bash scripts/build.sh catlass_examples`

### 4.2 运行示例程序
1. 编译成功后，可执行文件会生成在 `output/bin` 目录下
2. 切换到该目录：`cd output/bin`
3. 运行示例：`./<example_name> [参数]`

#### 4.2.1 运行示例
- 运行00_basic_matmul示例：`./00_basic_matmul 256 512 1024 0`
  - 参数说明：256（矩阵m轴）、512（矩阵n轴）、1024（矩阵k轴）、0（Device ID，可选，默认为0）

#### 4.2.2 运行结果验证
- 执行成功后，会输出：`Compare success.`，说明计算结果与预期一致

### 4.3 其他常用命令
- 运行整仓CI：`bash tests/run_all_test.sh`