# EpilogueMLASoftmax打开过程文档

## 一、背景与目标

### 1.1 背景
在MLA算子中，`EpilogueMLASoftmax`是一个Block层组件，封装了Online Softmax计算的实现。为了获得更细粒度的控制和优化能力，需要将其"打开"（open），即在Kernel层直接使用Tile API和向量运算API替代Block层的封装。

### 1.2 目标
- 移除对`EpilogueMLASoftmax`的依赖
- 在Kernel层直接使用Tile API（CopyGm2Ub、CopyUb2Gm）和向量运算API
- 保持原有功能和性能特性（Online Softmax算法）
- 为后续其他Epilogue组件的打开提供参考

## 二、打开前的代码结构

### 2.1 模板定义
```cpp
template <
    class ArchTag_,
    class L1TileShape_,
    class ElementQ_,
    class LayoutQ_,
    class ElementK_,
    class LayoutK_,
    class ElementS_,
    class LayoutS_,
    class BlockMmadPV,
    class EpilogueMLASoftmax,    // ← 需要移除的依赖
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
public:
    // 从EpilogueMLASoftmax中提取类型信息
    using ElementP = typename EpilogueMLASoftmax::ElementOutput;
    using LayoutP = typename EpilogueMLASoftmax::LayoutOutput;
    // ...
};
```

### 2.2 使用方式
```cpp
// 在operator()<AscendC::AIV>中
EpilogueMLASoftmax epilogueMLASoftmax(resource, tor, kvSplitCoreNum);  // 实例化Block组件

// 在循环中调用
epilogueMLASoftmax(
    gP[gmOffsetP], gS[gmOffsetS], layoutP, layoutS, actualBlockShapeQK, 
    nIdx, qHeadSplitSizeActual, softmaxPingPongFlag, glFlag
);
```

### 2.3 模板实例化
```cpp
// 在MLAFp16函数中
using PType = Gemm::GemmType<ElementP, LayoutP>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
using EpilogueMLASoftmax =
    Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLASoftmax, PType, SType, MaskType>;

using MLAKernel = MLAKernel<..., EpilogueMLASoftmax, ...>;
```

## 三、打开步骤详解

### 步骤1: 添加必要的头文件

**位置**: `mla_kernel.cpp` 文件开头

**修改内容**:
```cpp
#include "catlass/epilogue/tile/tile_copy.hpp"  // ← 新增
```

**说明**: 需要引入Epilogue Tile层的API定义，用于GM和UB之间的数据拷贝。

---

### 步骤2: 在MLAKernel类中添加Tile API类型定义

**位置**: `mla_kernel.cpp` 第115-140行（在MLAKernel类内部，BlockMmadQK类型定义之后）

**新增内容**:
```cpp
// Tile API types for EpilogueMLASoftmax (opened)
using PType = Gemm::GemmType<ElementP, LayoutP>;
using STypeSoftmax = Gemm::GemmType<ElementS, LayoutS>;
using TileCopySoftmax = Epilogue::Tile::TileCopy<ArchTag, STypeSoftmax, PType>;

// Copy操作类型
using CopyGmToUbS = typename TileCopySoftmax::CopyGmToUbC;
using CopyUbToGmP = typename TileCopySoftmax::CopyUbToGmD;

// Softmax相关常量（添加_SOFTMAX后缀避免命名冲突）
static constexpr uint32_t HALF_ELENUM_PER_BLK_SOFTMAX = 16;
static constexpr uint32_t FLOAT_BLOCK_SIZE_SOFTMAX = 8;
static constexpr uint32_t HALF_ELENUM_PER_VECCALC_SOFTMAX = 128;
static constexpr uint32_t FLOAT_VECTOR_SIZE_SOFTMAX = 64;
static constexpr uint32_t UB_TILE_SIZE_SOFTMAX = 16384;        // 64 * 128 * 2B
static constexpr uint32_t UB_LINE_SIZE_SOFTMAX = 512;          // 128 * 2 * 2B
static constexpr uint32_t HALF_ELENUM_PER_LINE_SOFTMAX = 256;  // 128 * 2
static constexpr uint32_t FLOAT_ELENUM_PER_LINE_SOFTMAX = 128; // 128
static constexpr uint32_t MULTIPLIER_SOFTMAX = 2;
static constexpr uint32_t HALF_VECTOR_SIZE_SOFTMAX = 128;
static constexpr uint32_t T_BLOCK_SIZE_SOFTMAX = 32 / 2;
static constexpr uint32_t UB_UINT8_LINE_SIZE_SOFTMAX = 512;
static constexpr uint32_t UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX = 16384;
static constexpr uint32_t HALF_DM_UB_SIZE_SOFTMAX = 128;
static constexpr uint32_t VECTOR_SIZE_SOFTMAX = 128;
static constexpr uint32_t HALF_LL_UB_SIZE_SOFTMAX = 256;
```

**关键点**:
- `TileCopy`需要3个模板参数：`ArchTag, CType, DType`（C是输入S，D是输出P）
- 所有常量需要添加`_SOFTMAX`后缀以避免命名冲突
- 常量值与Block层实现保持一致

---

### 步骤3: 添加辅助函数

**位置**: `mla_kernel.cpp` 第775-1150行（在MLAKernel类的private部分）

**新增内容**: 添加以下辅助函数

#### 3.1 SetMaskSoftmax
```cpp
CATLASS_DEVICE
void SetMaskSoftmax(int32_t len)
{
    uint64_t mask = 0;
    uint64_t one = 1;
    uint64_t temp = len % FLOAT_VECTOR_SIZE_SOFTMAX;
    for (int64_t i = 0; i < temp; i++) {
        mask |= one << i;
    }
    if (len == VECTOR_SIZE_SOFTMAX) {
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    } else if (len >= FLOAT_VECTOR_SIZE_SOFTMAX) {
        AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
    } else {
        AscendC::SetVectorMask<int8_t>(0x0, mask);
    }
}
```

#### 3.2 ReduceSumRepeatMSoftmax
```cpp
CATLASS_DEVICE
void ReduceSumRepeatMSoftmax(
    const AscendC::LocalTensor<float> &dst,
    const AscendC::LocalTensor<float> &src,
    uint32_t curRowNum,
    uint32_t kSeqTile,
    uint32_t kSeqTileRound)
{
    if (kSeqTile <= FLOAT_VECTOR_SIZE_SOFTMAX) {
        SetMaskSoftmax(kSeqTile);
        AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX);
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    } else {
        // 多段累加逻辑
        for (uint32_t rowsum_idx = 1; rowsum_idx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++rowsum_idx) {
            AscendC::Add<float, false>(...);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
            SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
            AscendC::Add<float, false>(...);
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::RepeatReduceSum<float, false>(dst, src, curRowNum, 0, 0, 1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX);
    }
}
```

#### 3.3 ReduceMaxRepeatMSoftmax
```cpp
CATLASS_DEVICE
void ReduceMaxRepeatMSoftmax(
    const AscendC::LocalTensor<float> &dst,
    const AscendC::LocalTensor<float> &src,
    const AscendC::LocalTensor<float> &tempTensor,
    uint32_t curRowNum,
    uint32_t kSeqTile,
    uint32_t kSeqTileRound)
{
    // 行方向求最大值，支持向量化处理
    // 实现细节见代码
}
```

#### 3.4 TensorSubValueRepeatMSoftmax
```cpp
CATLASS_DEVICE
void TensorSubValueRepeatMSoftmax(
    const AscendC::LocalTensor<float> &dst,
    const AscendC::LocalTensor<float> &src,
    const AscendC::LocalTensor<float> &MaxTensor,
    const AscendC::LocalTensor<float> &tempMaxTensor,
    uint32_t curRowNum,
    uint32_t subMRound,
    uint32_t kSeqTile,
    uint32_t kSeqTileRound)
{
    // 向量减法：dst = src - MaxTensor
    // 使用Brcb进行广播，然后向量化减法
}
```

#### 3.5 SubCoreComputeSoftmax
```cpp
CATLASS_DEVICE
void SubCoreComputeSoftmax(
    AscendC::GlobalTensor<ElementP> gOutput,
    AscendC::GlobalTensor<ElementS> gInput,
    const LayoutP &layoutOutput,
    const LayoutS &layoutInput,
    uint32_t nIdx,
    uint32_t softmaxPingPongFlag,
    uint32_t &glFlag,
    float tor,
    uint32_t kvSplitCoreNum,
    // UB buffer引用
    AscendC::LocalTensor<ElementP> &tvUbTensor16,
    AscendC::LocalTensor<float> &lpUbTensor32,
    AscendC::LocalTensor<float> &lsUbTensor,
    AscendC::LocalTensor<float> &lmUbTensor,
    AscendC::LocalTensor<float> &hmUbTensor,
    AscendC::LocalTensor<float> &gmUbTensor,
    AscendC::LocalTensor<float> &dmUbTensor,
    AscendC::LocalTensor<float> &llUbTensor,
    AscendC::LocalTensor<float> &tvUbTensor,
    // Tile API对象引用
    CopyGmToUbS &copyGmToUbS,
    CopyUbToGmP &copyUbToGmP)
{
    // Online Softmax核心计算逻辑
    // 详见步骤5的详细实现
}
```

**关键点**:
- 所有辅助函数都是私有成员函数
- 函数签名与Block层实现保持一致
- 使用`_SOFTMAX`后缀的常量

---

### 步骤4: 在operator()<AscendC::AIV>中分配UB Buffer和创建Tile API对象

**位置**: `mla_kernel.cpp` 第584-590行（在`operator()<AscendC::AIV>`函数中，获取tiling参数之后）

**修改前**:
```cpp
EpilogueMLASoftmax epilogueMLASoftmax(resource, tor, kvSplitCoreNum);
EpilogueMLARescaleO epilogueMLARescaleO(resource, kvSplitCoreNum);
```

**修改后**:
```cpp
// ========== EpilogueMLASoftmax opened - allocate UB buffers and create Tile API objects ==========
// Allocate UB space (same offsets as Block layer)
constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
constexpr uint32_t LP_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;
constexpr uint32_t LM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;
constexpr uint32_t HM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 1 * UB_UINT8_LINE_SIZE_SOFTMAX;
constexpr uint32_t DM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 6 * UB_UINT8_LINE_SIZE_SOFTMAX;
constexpr uint32_t LL_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 9 * UB_UINT8_LINE_SIZE_SOFTMAX;
constexpr uint32_t GM_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX + 13 * UB_UINT8_LINE_SIZE_SOFTMAX;
constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE_MLA_SOFTMAX;

auto tvUbTensor16Softmax = resource.ubBuf.template GetBufferByByte<ElementP>(LP_UB_TENSOR_OFFSET);
auto lpUbTensor32Softmax = resource.ubBuf.template GetBufferByByte<float>(LP_UB_TENSOR_OFFSET);
auto lsUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
auto lmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
auto hmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
auto gmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
auto dmUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
auto llUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
auto tvUbTensorSoftmax = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);

// Create Tile API objects for Softmax
CopyGmToUbS copyGmToUbS;
CopyUbToGmP copyUbToGmP;
// ========== End of EpilogueMLASoftmax buffer allocation ==========

EpilogueMLARescaleO epilogueMLARescaleO(resource, kvSplitCoreNum);
```

**关键点**:
- UB Buffer分配：9个buffer，用于存储中间计算结果
- Buffer偏移量与Block层实现保持一致
- Tile API对象在函数中创建（不是类成员）
- 所有buffer使用`Softmax`后缀避免命名冲突

---

### 步骤5: 替换epilogueMLASoftmax()调用为Tile API实现

**位置**: `mla_kernel.cpp` 第674-680行（在循环中）

**修改前**:
```cpp
epilogueMLASoftmax(
    gP[gmOffsetP], gS[gmOffsetS], layoutP, layoutS, actualBlockShapeQK, 
    nIdx, qHeadSplitSizeActual, softmaxPingPongFlag, glFlag
);
```

**修改后**: 完整的Tile API实现

**详细实现**:

```cpp
// ========== EpilogueMLASoftmax opened - direct Tile API usage ==========
uint32_t rowActual = actualBlockShapeQK.m();
uint32_t nActual = actualBlockShapeQK.n();
uint32_t tokenNumPerHead = rowActual / qHeadSplitSizeActual;

uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
uint32_t subBlockNum = AscendC::GetSubBlockNum();

uint32_t curHeadSplitSubBlock = qHeadSplitSizeActual / subBlockNum;
uint32_t curHeadThisSubBlock = (subBlockIdx == 0) ? curHeadSplitSubBlock : (qHeadSplitSizeActual - curHeadSplitSubBlock);

uint32_t rowActualThisSubBlock = curHeadThisSubBlock * tokenNumPerHead;
uint32_t rowOffsetSubBlock = subBlockIdx * curHeadSplitSubBlock * tokenNumPerHead;

if (rowActualThisSubBlock > 0) {
    int64_t offsetInput = layoutS.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
    auto gInputThisSubBlock = gS[gmOffsetS + offsetInput];
    auto layoutInputThisSubBlock = layoutS.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
    int64_t offsetOutput = layoutP.GetOffset(MatrixCoord(rowOffsetSubBlock, 0));
    auto gOutputThisSubBlock = gP[gmOffsetP + offsetOutput];
    auto layoutOutputThisSubBlock = layoutP.GetTileLayout(MatrixCoord(rowActualThisSubBlock, nActual));
    
    SubCoreComputeSoftmax(
        gOutputThisSubBlock, gInputThisSubBlock, layoutOutputThisSubBlock, layoutInputThisSubBlock,
        nIdx, softmaxPingPongFlag, glFlag, tor, kvSplitCoreNum,
        tvUbTensor16Softmax, lpUbTensor32Softmax, lsUbTensorSoftmax,
        lmUbTensorSoftmax, hmUbTensorSoftmax, gmUbTensorSoftmax,
        dmUbTensorSoftmax, llUbTensorSoftmax, tvUbTensorSoftmax,
        copyGmToUbS, copyUbToGmP
    );
}
// ========== End of EpilogueMLASoftmax opened code ==========
```

**SubCoreComputeSoftmax详细实现**:

```cpp
CATLASS_DEVICE
void SubCoreComputeSoftmax(...)
{
    uint32_t curRowNum = layoutInput.shape(0);
    uint32_t kSeqTile = layoutInput.shape(1);
    uint32_t kSeqTileRound = layoutInput.stride(0);
    uint32_t subMRound = (curRowNum + 16 - 1) / 16 * 16;
    uint32_t sub_m_d64 = (curRowNum + 63) / 64;
    uint64_t dmUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_DM_UB_SIZE_SOFTMAX);
    uint64_t llUbOffsetCurCycle = (uint64_t)(softmaxPingPongFlag * HALF_LL_UB_SIZE_SOFTMAX);
    
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    
    // 1. Copy S from GM to UB using Tile API
    LayoutS layoutDstUB(curRowNum, kSeqTile, kSeqTileRound);
    copyGmToUbS(lsUbTensor, gInput, layoutDstUB, layoutInput);

    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // 2. muls scale_value (S = S * tor)
    for (uint32_t mulsIdx = 0; mulsIdx < kSeqTile / FLOAT_VECTOR_SIZE_SOFTMAX; ++mulsIdx) {
        AscendC::Muls<float, false>(
            lsUbTensor[mulsIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
            lsUbTensor[mulsIdx * FLOAT_VECTOR_SIZE_SOFTMAX],
            tor,
            (uint64_t)0,
            curRowNum,
            AscendC::UnaryRepeatParams(1, 1, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX, kSeqTileRound / FLOAT_BLOCK_SIZE_SOFTMAX));
    }
    if (kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX > 0) {
        SetMaskSoftmax(kSeqTile % FLOAT_VECTOR_SIZE_SOFTMAX);
        AscendC::Muls<float, false>(...);
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    }
    AscendC::PipeBarrier<PIPE_V>();

    // 3. lm = rowmax(ls) - 计算每行的最大值
    ReduceMaxRepeatMSoftmax(lmUbTensor, lsUbTensor, lpUbTensor32, curRowNum, kSeqTile, kSeqTileRound);

    // 4. Online Softmax更新逻辑
    if (nIdx != 0) {
        // 不是第一块，需要与之前的最大值比较
        AscendC::Max<float, false>(hmUbTensor, lmUbTensor, gmUbTensor, ...);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(dmUbTensor[dmUbOffsetCurCycle], gmUbTensor, hmUbTensor, ...);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        // 第一块，直接复制
        AscendC::DataCopy(hmUbTensor, lmUbTensor, ...);
        AscendC::PipeBarrier<PIPE_V>();
    }
    // gm = hm
    AscendC::DataCopy(gmUbTensor, hmUbTensor, ...);
    AscendC::PipeBarrier<PIPE_V>();

    // Flash Decoding同步逻辑
    if (kvSplitCoreNum != 1) {
        if (nIdx == 0) {
            if (glFlag == 1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                glFlag = 0;
            }
        }
    }

    // 5. ls = ls - hm_block (减去最大值，数值稳定)
    TensorSubValueRepeatMSoftmax(lsUbTensor, lsUbTensor, hmUbTensor, tvUbTensor, 
                                 curRowNum, subMRound, kSeqTile, kSeqTileRound);

    // 6. Exp计算
    AscendC::Exp<float, false>(
        lsUbTensor, lsUbTensor, (uint64_t)0,
        (curRowNum * kSeqTileRound + FLOAT_VECTOR_SIZE_SOFTMAX - 1) / FLOAT_VECTOR_SIZE_SOFTMAX,
        AscendC::UnaryRepeatParams(1, 1, 8, 8));
    AscendC::PipeBarrier<PIPE_V>();

    // 7. lp = castfp32to16(ls) - 类型转换
    if (std::is_same<ElementP, bfloat16_t>::value) {
        AscendC::Cast<ElementP, float, false>(
            tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_RINT, ...);
    } else {
        AscendC::Cast<ElementP, float, false>(
            tvUbTensor16, lsUbTensor, AscendC::RoundMode::CAST_NONE, ...);
    }
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

    // 8. Copy P from UB to GM using Tile API
    LayoutP layoutSrcUB(curRowNum, kSeqTile, kSeqTileRound);
    copyUbToGmP(gOutput, tvUbTensor16, layoutOutput, layoutSrcUB);

    // 9. ll = rowsum(ls32) - 计算每行的和（用于后续rescale）
    ReduceSumRepeatMSoftmax(llUbTensor[llUbOffsetCurCycle], lsUbTensor, curRowNum, kSeqTile, kSeqTileRound);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
    AscendC::PipeBarrier<PIPE_V>();
}
```

**关键点**:
1. **SubBlock切分**: 支持多SubBlock并行处理，每个SubBlock处理部分head
2. **Tile API拷贝**: 使用`CopyGm2Ub`和`CopyUb2Gm`进行数据拷贝
3. **Online Softmax**: 实现多阶段Online Softmax算法，支持增量更新
4. **向量化运算**: 使用AscendC向量运算API（Muls、Exp、Cast、ReduceMax、ReduceSum等）
5. **同步点**: 保持所有原有的Event同步逻辑
6. **数值稳定**: 通过减去最大值保证数值稳定性

---

### 步骤6: 从模板参数中移除EpilogueMLASoftmax依赖

**位置**: `mla_kernel.cpp` 第31-43行（MLAKernel模板定义）和第1197-1225行（全局函数模板实例化）

**修改前**:
```cpp
template <
    class ArchTag_,
    class L1TileShape_,
    class ElementQ_,
    class LayoutQ_,
    class ElementK_,
    class LayoutK_,
    class ElementS_,
    class LayoutS_,
    class BlockMmadPV,
    class EpilogueMLASoftmax,    // ← 移除
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
    // ...
};
```

**修改后**:
```cpp
template <
    class ArchTag_,
    class L1TileShape_,
    class ElementQ_,
    class LayoutQ_,
    class ElementK_,
    class LayoutK_,
    class ElementS_,
    class LayoutS_,
    class BlockMmadPV,
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
    // ...
};
```

**全局函数修改**:

**修改前**:
```cpp
// Epilogue Block模块，实现Flash MLA中当前S基块的softmax
using PType = Gemm::GemmType<ElementP, LayoutP>;
using MaskType = Gemm::GemmType<ElementMask, LayoutMask>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using EpilogueMLASoftmax =
    Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MLASoftmax, PType, SType, MaskType>;

// ... 其他Block定义 ...

// Kernel level
using MLAKernel =
    MLAKernel<ArchTag, L1TileShape, ElementQ, LayoutQ, ElementK, LayoutK, ElementS, LayoutS,
              BlockMmadPV, EpilogueMLASoftmax, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
```

**修改后**:
```cpp
// GEMM Block模块，实现Flash MLA的P * V
using PType = Gemm::GemmType<ElementP, LayoutP>;
// (移除了EpilogueMLASoftmax的定义)

// ... 其他Block定义保持不变 ...

// Kernel level - BlockMmadQK and EpilogueMLASoftmax are opened, pass types directly instead
using MLAKernel =
    MLAKernel<ArchTag, L1TileShape, ElementQ, LayoutQ, ElementK, LayoutK, ElementS, LayoutS,
              BlockMmadPV, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
```

**关键点**:
- 从模板参数中移除了`EpilogueMLASoftmax`
- 移除了全局函数中的`EpilogueMLASoftmax`类型定义
- 需要同时修改`MLAFp16`和`MLABf16`两个函数
- `ElementP`和`LayoutP`从`BlockMmadPV`中提取（因为P是PV矩阵乘的输入）

---

## 四、关键注意事项

### 4.1 类型系统
- `TileCopy`需要3个模板参数：`ArchTag, CType, DType`（C是输入S，D是输出P）
- `ElementP`和`LayoutP`从`BlockMmadPV`中提取，不是从`EpilogueMLASoftmax`提取
- 所有常量需要添加`_SOFTMAX`后缀以避免命名冲突

### 4.2 内存管理
- UB Buffer: 9个buffer，用于存储中间计算结果
- Buffer偏移量与Block层实现保持一致
- Buffer分配在`operator()<AscendC::AIV>`函数中，不是类成员
- 使用ping-pong flag管理多阶段softmax的buffer切换

### 4.3 Online Softmax算法
- **多阶段更新**: 不是第一块时需要与之前的最大值比较
- **数值稳定**: 通过减去最大值（`ls = ls - hm`）保证数值稳定性
- **累加逻辑**: `ll`存储每行的和，用于后续rescale操作
- **Flash Decoding支持**: 支持多核Flash Decoding的同步逻辑

### 4.4 向量化运算
- 使用`Muls`进行标量乘法（`S = S * tor`）
- 使用`Exp`进行指数运算
- 使用`Cast`进行类型转换（float -> half/bf16）
- 使用`ReduceMax`和`ReduceSum`进行行方向归约
- 使用`Add`、`Sub`、`Max`进行向量运算

### 4.5 同步逻辑
- 保持所有原有的Event同步点
- 使用ping-pong flag管理buffer切换
- 确保数据依赖正确（等待QK计算完成）

### 4.6 SubBlock切分
- 支持多SubBlock并行处理
- 每个SubBlock处理部分head
- 需要正确计算offset和layout

### 4.7 命名规范
- 所有Softmax相关的类型和常量添加`_SOFTMAX`后缀
- 所有buffer添加`Softmax`后缀
- 避免与其他组件的命名冲突

---

## 五、验证方法

### 5.1 编译验证
```bash
cd build
make 19_mla
```
确保没有编译错误。

### 5.2 功能验证
运行测试用例，确保结果与golden数据一致：
```bash
./examples/19_mla/19_mla <参数>
```

### 5.3 性能验证
对比打开前后的性能，确保没有性能回退。

### 5.4 数值验证
- 验证Online Softmax的正确性（多阶段更新）
- 验证数值稳定性（大值情况）
- 验证Flash Decoding场景

---

## 六、修改文件清单

### 6.1 主要修改文件
- `examples/19_mla/mla_kernel.cpp`
  - 添加Epilogue Tile API头文件
  - 添加Tile API类型定义
  - 添加辅助函数（SetMask、ReduceSum、ReduceMax、TensorSub、SubCoreCompute）
  - 在operator()<AscendC::AIV>中分配UB buffer和创建Tile API对象
  - 替换epilogueMLASoftmax调用为Tile API实现
  - 从模板参数中移除EpilogueMLASoftmax依赖
  - 修改全局函数中的模板实例化

### 6.2 不需要修改的文件
- `examples/19_mla/mla.cpp` - 只调用全局函数，不涉及模板实例化
- `examples/19_mla/mla_kernel_tp1_spec.cpp` - TP1特化版本，需要单独处理

---

## 七、打开前后对比

### 7.1 代码行数
- 打开前：EpilogueMLASoftmax调用约3行
- 打开后：Tile API实现约200行（包括辅助函数）
- 增加：约197行代码

### 7.2 依赖关系
- 打开前：依赖`EpilogueMLASoftmax` Block组件
- 打开后：直接依赖Tile API和向量运算API，无Block层依赖

### 7.3 控制粒度
- 打开前：Block层封装，控制粒度粗
- 打开后：Tile层直接调用，控制粒度细，可以优化向量运算

### 7.4 功能保持
- ✅ Online Softmax算法完全保持
- ✅ 多阶段更新逻辑完全保持
- ✅ Flash Decoding支持完全保持
- ✅ 数值稳定性保证完全保持

---

## 八、后续工作

### 8.1 其他Block组件
按照相同的模式，可以继续打开：
- `BlockMmadPV` - P * V 矩阵乘
- `EpilogueMLARescaleO` - O基块更新
- `EpilogueMLAFDRescaleO` - Flash Decoding

### 8.2 TP1特化版本
`mla_kernel_tp1_spec.cpp`也需要按照相同方式进行打开。

### 8.3 性能优化
打开后可以进行更细粒度的优化：
- 向量运算的流水线优化
- UB buffer的复用优化
- 同步点的优化

---

## 九、总结

通过以上步骤，我们成功将`EpilogueMLASoftmax`从Block层打开到Tile层，实现了：

1. ✅ **完全移除EpilogueMLASoftmax依赖** - 模板参数和类型定义都不再依赖Block组件
2. ✅ **直接使用Tile API** - 在Kernel层直接调用CopyGm2Ub和CopyUb2Gm
3. ✅ **直接使用向量运算API** - 在Kernel层直接调用Muls、Exp、Cast、ReduceMax、ReduceSum等
4. ✅ **保持功能正确性** - Online Softmax算法、多阶段更新、Flash Decoding支持都得到保持
5. ✅ **代码结构清晰** - 通过注释明确标识打开后的代码段，辅助函数组织良好

这个打开过程为后续其他Epilogue组件的打开提供了完整的参考模板，特别是对于需要复杂向量运算的组件。

