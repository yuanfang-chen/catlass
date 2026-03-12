---
name: catlass-operator-frame-adapter-torch
description: PTA 适配。包含 aclnn 适配和算子 kernel 直调适配，以及与之相关的 Kernel 实现约定与 Tiling 策略，完成算子与 PyTorch 框架的接口对接，确保算子可在 PyTorch 环境中正常调用。在做 PyTorch 接口封装、aclnn/直调适配、Kernel 或 Tiling 实现时使用。
---

# catlass 算子 PTA 适配（PyTorch）

## 接口封装

- 使用 pybind11/torch 封装 shared_lib 的 C++ 接口
- 处理 at::Tensor ↔ 设备指针的转换
- 处理 dtype 和 trans 等参数

## 适配类型

- **aclnn 适配**
- **算子 kernel 直调适配**

## Kernel 实现（直调路径下）

- 实现模板类或具体 kernel 调用封装（如 XxxKernelCaller 或等价结构）
- 按算子需求完成类型与参数组合支持

### 实现约定

- 遵循项目内 kernel 实现规范（若有 kernel_impl_guide 等则按其约定）
- padding_splitk 类 kernel 在 kernel 内计算 aNeedPadding/bNeedPadding
- CType 为中间累加类型（通常为 fp32）

### 反模式

- 类型组合支持需在设计阶段明确，避免遗漏

## Tiling 策略（与适配配合时）

- 根据设计文档生成数据分片逻辑
- 实现任务划分机制，确保适配硬件架构
- 可参考现有 kernel 中的 LayoutSelector 和 blockNum 计算
- 保持与 example 一致的 tile shape 配置

## 将 example 封装为 pybind 接口（直调路径）

**模板工程**：本 skill 下 **templates/pybind_interface/**（参考 ascendc-operator-frame-adapter-torch 的 templates 结构，内含以 matmul_add 为示例的完整参考代码与检查清单）。

- **README.md**：封装步骤、检查清单、与仓库路径对应表、「输出缓冲=某输入」时的处理说明。
- **shared_lib/**：kernel 示例与 `catlass_kernel.h` 声明片段。
- **wrapper/**：wrapper 头文件/实现示例、在 `catlass_kernel_wrapper.cpp` 中的 `RunXxx` 片段。
- **bindings/**：pybind 与 torch 注册片段。
- **tests/**：单测示例。

按 README 中顺序增改：1) shared_lib kernel + 声明 2) wrapper（GetKernelInfo/AllocOutput + RunXxx，必要时先 `output.copy_(tensor)`）3) bindings 4) tests。封装新算子时拷贝示例到仓库对应路径后替换算子名与参数即可。
