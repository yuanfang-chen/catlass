---
name: catlass-operator-workflow
description: 提供 catlass 算子开发全流程指导，编排环境配置、工程创建、文档生成、Kernel 生成、编译调试、PTA 适配与精度验证。当用户需要进行 catlass 算子开发或需要全流程视角时使用。
---

# catlass 算子开发全流程指南

流程按以下 skill 划分，具体步骤见各 skill：

| Skill | 职责 |
|-------|------|
| catlass-operator-env-config | 环境配置：前置检查，catlass/torch_npu/CANN 安装与环境变量校验 |
| catlass-operator-project-init | 工程创建：创建 catlass 算子工程与目录结构 |
| catlass-operator-doc-gen | 文档生成：基于测试文件 docstring 与模板生成接口文档 |
| catlass-operator-compile-debug | 编译调试：仅 pybind 扩展编译，语法/依赖/版本问题排查 |
| catlass-operator-frame-adapter-torch | PTA 适配：aclnn 与 kernel 直调、Kernel/Tiling 实现约定，PyTorch 对接 |
| catlass-operator-precision-eval | 精度验证：与标杆对比、精度分析与报告 |

## 1. 环境配置（catlass-operator-env-config）

### 1.1 环境前置检查
- 检查系统 Python 环境：若找不到 torch，使用系统 Python（`/usr/bin/python3`）
- 检查 CANN 包安装：执行 `source <CANN路径>/ascend-toolkit/set_env.sh`
- 验证环境变量配置：确保 CMake 能找到 Torch

### 1.2 环境准备步骤
1. 切换到系统 Python：`export PATH="/usr/bin:$PATH"`
2. 加载 CANN 环境：`source <CANN路径>/ascend-toolkit/set_env.sh`
3. 验证环境：执行构建前检查命令

## 2. 工程创建（catlass-operator-project-init）

### 2.1 项目结构（catlass）
见 catlass-operator-project-init：`python_extension/`（含 `src/`、`torch_catlass/`）与 `tests/`，以及交付件（wheel、可选 .so）。

### 2.2 算子注册与扩展
- 在相应 CMake/绑定配置中注册新算子
- 在 `src/wrapper`、`src/bindings` 及 `torch_catlass` 中同步添加

## 3. 文档生成（catlass-operator-doc-gen）

### 3.1 接口文档生成
- 基于**测试文件**（如 `tests/test_python_extension.py`）中的 **docstring**（类/方法/函数的文档字符串）生成接口文档
- 包含样例信息、接口参数/输出说明、约束信息

### 3.2 文档规范
- 文档结构与测试代码中的 docstring 对应
- 使用标准 Markdown 链接进行引用

## 4. 编译调试（catlass-operator-compile-debug）

### 4.1 编译步骤
- 仅编译 pybind 扩展：`bash scripts/build.sh python_extension`。若 CMake 报错找不到 pybind11/Torch，需传 `-Dpybind11_DIR=...`、`-DCMAKE_PREFIX_PATH=...`（详见 catlass-operator-compile-debug）；或使用 `.cursor/skills/catlass-pybind-compile-debug/scripts/build_python_extension.sh` 自动注入后执行 build.sh。
- 安装生成的 wheel：`pip install torch_catlass-xxxxx.whl`（以 output/python_extension 下实际产物为准）。

### 4.2 调试方法
- 排查语法错误、依赖缺失、版本不兼容等问题
- 定位错误根源并给出解决方案
- 构建失败时按任务流约定进行重试和记录

## 5. PTA 适配（catlass-operator-frame-adapter-torch）

Kernel 实现约定与 Tiling 策略均归属本 skill，详见 catlass-operator-frame-adapter-torch。

### 5.1 接口封装
- 使用 pybind11/torch 封装 shared_lib 或等价 C++ 接口
- 处理 at::Tensor ↔ 设备指针的转换
- 处理 dtype、trans 等参数

### 5.2 适配类型
- aclnn 适配
- 算子 kernel 直调适配（含 Kernel 实现约定与 Tiling 策略）

## 6. 精度验证（catlass-operator-precision-eval）

### 6.1 测试规范
- 编写与 `tests/test_python_extension.py` 风格一致的测试：继承 `TestCase`，使用 `assertRtolEqual` 等，在 NPU 上与标杆对比
- 实现与标杆隔离的 Golden 输入构造（必要时区分 A_ori/B_ori 与 A/B）
- 与标杆实现进行精度对比

### 6.2 验证步骤
- 运行对应测试文件：如 `pytest tests/test_python_extension.py`；单测某算子可用 `pytest tests/test_python_extension.py -k test_<op>_pybind -v`。
- 分析精度异常原因
- 生成精度测试报告

## 反模式清单

### NEVER
- 忽略环境准备步骤导致构建失败
- 在测试中未与标杆正确隔离或 Golden 输入构造不规范
- 未按 `scripts/build.sh python_extension` 仅编译 pybind 扩展时的约定执行

## 常见陷阱和边缘情况

### 环境问题
- CMake 找不到 Torch 导致构建失败
- CANN 环境未正确加载

### 代码问题
- 类型组合支持不明确
- padding_splitk 类 kernel 的 aNeedPadding/bNeedPadding 计算错误

### 测试问题
- Golden 输入构造不符合规范
- 测试风格与 `tests/test_python_extension.py` 不一致

## 参考资料

- 项目内 `examples/python_extension/README.md`（编译、安装、运行说明）
- 测试参考：`tests/test_python_extension.py`（用例结构、Golden 构造、精度对比方式）
