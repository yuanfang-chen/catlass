# MLA算子Tile层重构分析文档

## 一、MLA调用链路梳理

### 1.1 整体调用链路

```
Host侧 (mla.cpp)
    ↓
    Run() 函数
    ↓
    MLAFp16/MLABf16/MLATp1SpecFp16/MLATp1SpecBf16 (全局入口函数)
    ↓
Device侧 (mla_kernel.cpp / mla_kernel_tp1_spec.cpp)
    ↓
    MLAKernel / MLAKernelTp1Spec::operator()()
    ↓
    ├─ AIC核心 (operator()<AscendC::AIC>)
    │   ├─ BlockMmadQK (Q * K^T 矩阵乘)
    │   └─ BlockMmadPV (P * V 矩阵乘)
    │
    └─ AIV核心 (operator()<AscendC::AIV>)
        ├─ EpilogueMLASoftmax (Softmax计算)
        ├─ EpilogueMLARescaleO (O基块更新)
        └─ EpilogueMLAFDRescaleO (Flash Decoding，可选)
```

### 1.2 详细调用流程

#### 1.2.1 Host侧流程 (mla.cpp)
1. **参数解析**: `Options::Parse()` 解析命令行参数
2. **内存分配**: 分配Host和Device内存
3. **数据加载**: 从文件读取输入数据（q, qRope, k, kRope, blockTable等）
4. **Tiling计算**: `MLATiling::GetMLATilingParam()` 计算分核参数
5. **Kernel启动**: 根据tilingKey选择对应的Kernel函数
   - `tilingKey == 0`: `MLAFp16`
   - `tilingKey == 1`: `MLABf16`
   - `tilingKey == 4`: `MLATp1SpecFp16`
   - `tilingKey == 5`: `MLATp1SpecBf16`
6. **结果验证**: 与golden数据比对

#### 1.2.2 Device侧流程 (mla_kernel.cpp)

**AIC核心执行流程**:
```
for (每个process任务) {
    for (nIdx = 0; nIdx < nLoop + 1; nIdx++) {
        if (nIdx != nLoop) {
            // 阶段1: Q * K^T
            blockMmadQK(...);  // Block层调用
            // 内部使用: TileCopy (GM->L1, L1->L0) + TileMmad
        }
        if (nIdx != 0) {
            // 阶段2: P * V
            blockMmadPV(...);  // Block层调用
            // 内部使用: TileCopy (GM->L1, L1->L0) + TileMmad
        }
    }
}
```

**AIV核心执行流程**:
```
for (每个process任务) {
    for (nIdx = 0; nIdx < nLoop + 1; nIdx++) {
        if (nIdx != nLoop) {
            // 阶段3: Softmax
            epilogueMLASoftmax(...);  // Block层调用
            // 内部使用: TileCopy (GM->UB, UB->GM) + Tile级向量运算
        }
        if (nIdx != 0) {
            // 阶段4: RescaleO
            epilogueMLARescaleO(...);  // Block层调用
            // 内部使用: TileCopy (GM->UB, UB->GM) + Tile级向量运算
        }
    }
}
// 可选: Flash Decoding
if (kvSplitCoreNum != 1) {
    epilogueMLAFDRescaleO(...);  // Block层调用
}
```

## 二、需要打开的Block组件

### 2.1 Block组件概览

MLA算子共使用了**5个Block组件**，需要全部打开为Tile层实现：

| Block组件 | 功能 | 位置 | 对应文件 |
|----------|------|------|---------|
| `BlockMmadQK` | Q * K^T 矩阵乘 | AIC核心 | `block_mmad_mla_qk.hpp` / `block_mmad_mla_qk_tp1_spec.hpp` |
| `BlockMmadPV` | P * V 矩阵乘 | AIC核心 | `block_mmad_mla_pv.hpp` / `block_mmad_mla_pv_tp1_spec.hpp` |
| `EpilogueMLASoftmax` | Online Softmax | AIV核心 | `block_epilogue_mla_softmax.hpp` / `block_epilogue_mla_tp1_softmax.hpp` |
| `EpilogueMLARescaleO` | O基块更新 | AIV核心 | `block_epilogue_mla_rescale_o.hpp` / `block_epilogue_mla_tp1_rescale_o.hpp` |
| `EpilogueMLAFDRescaleO` | Flash Decoding | AIV核心 | `block_epilogue_mla_fd_rescale_o.hpp` |

### 2.2 BlockMmadQK - 需要打开的Tile操作

**当前Block层实现位置**:
- 通用版本: `include/catlass/gemm/block/block_mmad_mla_qk.hpp`
- TP1特化版本: `include/catlass/gemm/block/block_mmad_mla_qk_tp1_spec.hpp`

**需要打开的Tile层操作**:

1. **数据拷贝操作 (TileCopy)**:
   - `CopyGmToL1A`: Q和QRope从Global Memory拷贝到L1 Buffer
   - `CopyGmToL1B`: K和KRope从Global Memory拷贝到L1 Buffer
   - `CopyL1ToL0A`: Q从L1 Buffer拷贝到L0 Buffer
   - `CopyL1ToL0B`: K从L1 Buffer拷贝到L0 Buffer

2. **矩阵乘操作 (TileMmad)**:
   - `TileMmad`: L0 Buffer上的矩阵乘累加操作
   - 需要处理embed维度的切分（embed + embedRope）

3. **特殊处理**:
   - Q和QRope的拼接逻辑
   - K和KRope的拼接逻辑
   - Embed维度的切分循环（EMBED_SPLIT_LOOP = 5）
   - Ping-pong buffer管理

**关键代码位置** (block_mmad_mla_qk.hpp):
- 行140-153: Q和QRope的GM->L1拷贝
- 行158-166: K和KRope的GM->L1拷贝
- 行177-197: L1->L0拷贝和MMAD循环
- 行205-208: TileMmad调用

### 2.3 BlockMmadPV - 需要打开的Tile操作

**当前Block层实现位置**:
- 通用版本: `include/catlass/gemm/block/block_mmad_mla_pv.hpp`
- TP1特化版本: `include/catlass/gemm/block/block_mmad_mla_pv_tp1_spec.hpp`

**需要打开的Tile层操作**:

1. **数据拷贝操作 (TileCopy)**:
   - `CopyGmToL1A`: P从Global Memory拷贝到L1 Buffer
   - `CopyGmToL1B`: V从Global Memory拷贝到L1 Buffer
   - `CopyL1ToL0A`: P从L1 Buffer拷贝到L0 Buffer
   - `CopyL1ToL0B`: V从L1 Buffer拷贝到L0 Buffer
   - `CopyL0CToGm`: 结果从L0 Buffer拷贝到Global Memory

2. **矩阵乘操作 (TileMmad)**:
   - `TileMmad`: L0 Buffer上的矩阵乘累加操作

3. **特殊处理**:
   - Embed维度的切分循环（EMBED_SPLIT_LOOP = 4）
   - 等待softmax完成的同步逻辑
   - Ping-pong buffer管理

**关键代码位置** (block_mmad_mla_pv.hpp):
- 数据拷贝和MMAD的循环逻辑
- 与softmax的同步点

### 2.4 EpilogueMLASoftmax - 需要打开的Tile操作

**当前Block层实现位置**:
- 通用版本: `include/catlass/epilogue/block/block_epilogue_mla_softmax.hpp`
- TP1特化版本: `include/catlass/epilogue/block/block_epilogue_mla_tp1_softmax.hpp`

**需要打开的Tile层操作**:

1. **数据拷贝操作 (TileCopy)**:
   - `CopyGmToUb`: S从Global Memory拷贝到UB Buffer
   - `CopyUbToGm`: P从UB Buffer拷贝到Global Memory

2. **Tile级向量运算**:
   - 行方向ReduceSum (计算每行的最大值和sum)
   - 向量化Softmax计算
   - 向量化Exp计算
   - 向量化除法运算

3. **特殊处理**:
   - Online Softmax算法实现
   - 多阶段softmax更新逻辑
   - UB Buffer的ping-pong管理
   - 向量mask设置（处理非对齐数据）

**关键代码位置** (block_epilogue_mla_softmax.hpp):
- 行118-151: ReduceSumRepeatM (行方向求和)
- 行153-200: Softmax计算主循环
- 行202-250: Online softmax更新逻辑

### 2.5 EpilogueMLARescaleO - 需要打开的Tile操作

**当前Block层实现位置**:
- 通用版本: `include/catlass/epilogue/block/block_epilogue_mla_rescale_o.hpp`
- TP1特化版本: `include/catlass/epilogue/block/block_epilogue_mla_tp1_rescale_o.hpp`

**需要打开的Tile层操作**:

1. **数据拷贝操作 (TileCopy)**:
   - `CopyGmToUb`: OTmp从Global Memory拷贝到UB Buffer
   - `CopyUbToGm`: O从UB Buffer拷贝到Global Memory

2. **Tile级向量运算**:
   - 向量化乘法 (OUpdate = OTmp * scale)
   - 向量化加法 (O = O + OUpdate)
   - 向量化类型转换 (float -> half/bf16)

3. **特殊处理**:
   - Rescale操作（基于l和m值）
   - 多核Flash Decoding支持
   - 最后一块的特殊处理逻辑

**关键代码位置** (block_epilogue_mla_rescale_o.hpp):
- Rescale计算逻辑
- O更新逻辑

### 2.6 EpilogueMLAFDRescaleO - 需要打开的Tile操作

**当前Block层实现位置**:
- `include/catlass/epilogue/block/block_epilogue_mla_fd_rescale_o.hpp`

**需要打开的Tile层操作**:

1. **数据拷贝操作 (TileCopy)**:
   - `CopyGmToUb`: OCoreTmp和l从Global Memory拷贝到UB Buffer
   - `CopyUbToGm`: O从UB Buffer拷贝到Global Memory

2. **Tile级向量运算**:
   - 多核结果的聚合
   - Flash Decoding的rescale计算
   - 向量化类型转换

3. **特殊处理**:
   - 多核数据聚合逻辑
   - Flash Decoding算法实现

## 三、Tile层API依赖

### 3.1 Gemm Tile API

**位置**: `include/catlass/gemm/tile/`

需要使用的Tile API:
- `TileMmad`: 矩阵乘累加
  - 位置: `tile_mmad.hpp`
  - 功能: L0 Buffer上的矩阵乘运算

- `TileCopy`: 数据拷贝
  - 位置: `tile_copy.hpp`
  - 包含的操作:
    - `CopyGmToL1A`: GM -> L1 (A矩阵)
    - `CopyGmToL1B`: GM -> L1 (B矩阵)
    - `CopyL1ToL0A`: L1 -> L0 (A矩阵)
    - `CopyL1ToL0B`: L1 -> L0 (B矩阵)
    - `CopyL0CToGm`: L0 -> GM (C矩阵)

### 3.2 Epilogue Tile API

**位置**: `include/catlass/epilogue/tile/`

需要使用的Tile API:
- `CopyGm2Ub`: Global Memory -> UB Buffer
- `CopyUb2Gm`: UB Buffer -> Global Memory
- 向量运算API (通过AscendC基础API实现)

## 四、重构实施建议

### 4.1 重构步骤

1. **第一步: BlockMmadQK重构**
   - 在Kernel层直接调用TileCopy和TileMmad
   - 实现Q/QRope和K/KRope的拼接逻辑
   - 实现embed维度的切分循环
   - 管理L1和L0的ping-pong buffer

2. **第二步: BlockMmadPV重构**
   - 在Kernel层直接调用TileCopy和TileMmad
   - 实现embed维度的切分循环
   - 实现与softmax的同步逻辑

3. **第三步: EpilogueMLASoftmax重构**
   - 在Kernel层直接调用TileCopy和向量运算
   - 实现Online Softmax算法
   - 实现UB Buffer的管理

4. **第四步: EpilogueMLARescaleO重构**
   - 在Kernel层直接调用TileCopy和向量运算
   - 实现Rescale逻辑

5. **第五步: EpilogueMLAFDRescaleO重构**
   - 在Kernel层直接调用TileCopy和向量运算
   - 实现Flash Decoding逻辑

### 4.2 注意事项

1. **内存管理**:
   - L1 Buffer的分配和释放
   - L0 Buffer的ping-pong管理
   - UB Buffer的管理

2. **同步点**:
   - AIC和AIV核心之间的同步（CrossCoreFlag）
   - 流水线之间的同步（Event ID）
   - 数据依赖的同步

3. **性能优化**:
   - 保持现有的ping-pong buffer策略
   - 保持数据预取和流水线掩盖
   - 保持embed维度切分的优化

4. **代码复用**:
   - 通用版本和TP1特化版本的差异处理
   - 公共逻辑的提取

## 五、总结

需要打开的Block组件共**5个**，涉及的主要Tile操作包括:

1. **TileCopy操作** (8种):
   - GM <-> L1 (Q, QRope, K, KRope, P, V)
   - L1 <-> L0 (A, B矩阵)
   - L0 -> GM (C矩阵)
   - GM <-> UB (Epilogue相关)

2. **TileMmad操作** (2种):
   - QK矩阵乘
   - PV矩阵乘

3. **Tile级向量运算** (多种):
   - ReduceSum
   - Softmax计算
   - 向量化乘加
   - 类型转换

重构后，Kernel层将直接使用Tile层API，实现更细粒度的控制和优化。

