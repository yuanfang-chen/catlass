---
name: catlass-operator-design
description: 方案设计。基于需求文档，设计算子整体实现方案，明确接口定义、tiling策略、kernel实现，生成详细设计文档，为后续编码提供依据。在接到算子需求、需要产出设计文档时使用。
---

# catlass 算子方案设计

## 设计内容

- **接口定义**：确定 Python/Torch 接口参数和返回值
- **Tiling 策略**：设计数据分片和任务划分方案
- **Kernel 实现**：规划核心计算逻辑
- **详细设计文档**：生成设计文档，为后续编码提供依据

## 设计原则

- 与对应 catlass_priv example 的算法与配置保持一致
- 保留 KernelChooser 与 visit 结构，便于扩展
- 考虑数据类型和转置组合的支持
