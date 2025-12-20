# catlass_cppgen

## 项目介绍

`catlass_cppgen` 是一个基于 Python 的代码生成框架，用于构建和生成 CATLASS 高性能算子。该框架提供了灵活的接口来定义算子参数、选择优化策略，并自动生成对应的 C++ 核函数代码。

### 主要特性

- **算子代码生成**：通过 Python API 定义算子参数，自动生成优化的 C++ 核函数代码
- **灵活的调优接口**：支持自定义TileShape、DispatchPolicy等参数
- **多架构支持**：支持多种硬件架构
- **类型安全**：提供完整的数据类型和布局抽象

## 支持的算子

目前项目主要支持 GEMM（通用矩阵乘法）算子，具体支持的 kernel 类型如下：

| 算子类型 | Kernel 类 | 使用条件 |
|---------|----------|---------|
| **基础矩阵乘法** | `BasicMatmulKernel` | • 输入张量 A 和 B 为 2 维<br>• `alpha = 1.0` 且 `beta = 0.0`<br>• 支持可选的 Bias 参数 |
| **批处理矩阵乘法** | `BatchedMatmulKernel` | • 输入张量 A 和 B 为 3 维（batchCount, M, K）和（batchCount, K, N）<br>• 所有批次共享相同的矩阵维度<br>• `alpha = 1.0` 且 `beta = 0.0` |

### 算子选择逻辑

框架会根据输入张量的维度和算子参数自动选择合适的 kernel：

1. **批处理检测**：如果输入张量 A 和 B 都是 3 维，且第一维（batchCount维度）相同，则自动选择 `BatchedMatmulKernel`
2. **基础矩阵乘法**：如果输入张量是 2 维，且满足 `alpha=1.0` 和 `beta=0.0`，则选择 `BasicMatmulKernel`
3. **参数限制**：当前版本要求 `alpha=1.0` 且 `beta` 为 `0.0` 或 `1.0`（通过 `can_implement()` 方法检查）

## 安装

### 从源码安装

1. **构建分发包**：
   ```bash
   pip install build
   python -m build
   ```
   这会在 `dist/` 目录下生成 `.whl` 和 `.tar.gz` 文件。

2. **安装分发包**：
   ```bash
   pip install dist/catlass_cppgen-0.1.0-py3-none-any.whl
   ```
   或者：
   ```bash
   pip install dist/catlass_cppgen-0.1.0.tar.gz
   ```

3. **直接安装（开发模式）**：
   ```bash
   pip install -e .
   ```

### 从本地目录安装

如果您想直接从项目目录安装：
```bash
pip install .
```

## 使用样例

详细的使用示例和 API 文档请参考 [Kernel API 文档](docs/kernel_api.md)。

该文档包含：
- 完整的代码生成示例
- Kernel 基类 API 说明
- 调优接口使用方法
- 代码生成方法详解
