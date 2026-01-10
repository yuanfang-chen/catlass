# BlockMmadQK打开过程文档

## 一、背景与目标

### 1.1 背景
在MLA算子中，`BlockMmadQK`是一个Block层组件，封装了Q * K^T矩阵乘的实现。为了获得更细粒度的控制和优化能力，需要将其"打开"（open），即在Kernel层直接使用Tile API替代Block层的封装。

### 1.2 目标
- 移除对`BlockMmadQK`的依赖
- 在Kernel层直接使用Tile API（TileCopy和TileMmad）
- 保持原有功能和性能特性
- 为后续其他Block组件的打开提供参考

## 二、打开前的代码结构

### 2.1 模板定义
```cpp
template <
    class BlockMmadQK,        // ← 需要移除的依赖
    class BlockMmadPV,
    class EpilogueMLASoftmax,
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
public:
    // 从BlockMmadQK中提取类型信息
    using ArchTag = typename BlockMmadQK::ArchTag;
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;
    // ...
};
```

### 2.2 使用方式
```cpp
// 在operator()<AscendC::AIC>中
BlockMmadQK blockMmadQK(resource);  // 实例化Block组件

// 在循环中调用
blockMmadQK(
    gQ[gQOffset], gQRope[gQRopeOffset], gK[kvOffset], gKRope[kvOffsetRope], 
    gS[gSOffset], layoutQ, layoutQRope, layoutK, layoutKRope, layoutS, 
    actualBlockShapeQK, qShapeSingleNd, qHeads, nIdx
);
```

### 2.3 模板实例化
```cpp
// 在MLAFp16函数中
using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShape, L0TileShape, QType, KType, SType>;
using MLAKernel = MLAKernel<BlockMmadQK, BlockMmadPV, ...>;
```

## 三、打开步骤详解

### 步骤1: 添加必要的头文件

**位置**: `mla_kernel.cpp` 文件开头

**修改内容**:
```cpp
#include "catlass/gemm/tile/tile_copy.hpp"  // ← 新增
#include "catlass/gemm/tile/tile_mmad.hpp"   // ← 新增
```

**说明**: 需要引入Tile层的API定义。

---

### 步骤2: 修改MLAKernel模板定义

**位置**: `mla_kernel.cpp` 第31-53行

**修改前**:
```cpp
template <
    class BlockMmadQK,        // ← 移除
    class BlockMmadPV,
    class EpilogueMLASoftmax,
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
public:
    using ArchTag = typename BlockMmadQK::ArchTag;  // ← 从BlockMmadQK提取
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    // ...
};
```

**修改后**:
```cpp
template <
    class ArchTag_,            // ← 直接接受类型参数
    class L1TileShape_,
    class ElementQ_,
    class LayoutQ_,
    class ElementK_,
    class LayoutK_,
    class ElementS_,
    class LayoutS_,
    class BlockMmadPV,
    class EpilogueMLASoftmax,
    class EpilogueMLARescaleO,
    class EpilogueMLAFDRescaleO>
class MLAKernel {
public:
    using ArchTag = ArchTag_;              // ← 直接使用传入的类型
    using L1TileShape = L1TileShape_;
    using ElementQ = ElementQ_;
    using LayoutQ = LayoutQ_;
    using ElementK = ElementK_;
    using LayoutK = LayoutK_;
    using ElementS = ElementS_;
    using LayoutS = LayoutS_;
    // ...
};
```

**关键点**:
- 不再依赖`BlockMmadQK`来获取类型信息
- 直接通过模板参数传递类型信息
- 保持其他Block组件的依赖不变

---

### 步骤3: 添加Tile API类型定义

**位置**: `mla_kernel.cpp` 第75-99行（在MLAKernel类内部）

**新增内容**:
```cpp
// Tile API types for BlockMmadQK (opened)
using QType = Gemm::GemmType<ElementQ, LayoutQ>;
using KType = Gemm::GemmType<ElementK, LayoutK>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using TileCopyQK = Gemm::Tile::TileCopy<ArchTag, QType, KType, SType>;
using TileMmadQK = Gemm::Tile::TileMmad<ArchTag, QType, KType, void>;  // BiasType is void

// 从TileCopy中提取各种Copy操作类型
using CopyGmToL1AQK = typename TileCopyQK::CopyGmToL1A;
using CopyGmToL1BQK = typename TileCopyQK::CopyGmToL1B;
using CopyL1ToL0AQK = typename TileCopyQK::CopyL1ToL0A;
using CopyL1ToL0BQK = typename TileCopyQK::CopyL1ToL0B;
using CopyL0CToGmQK = typename TileCopyQK::CopyL0CToGm;

// 定义累加器类型和Layout类型
using ElementAccumulatorQK =
    typename Gemm::helper::ElementAccumulatorSelector<ElementQ, ElementK>::ElementAccumulator;
using LayoutAInL1QK = typename CopyL1ToL0AQK::LayoutSrc;
using LayoutBInL1QK = typename CopyL1ToL0BQK::LayoutSrc;
using LayoutAInL0QK = typename CopyL1ToL0AQK::LayoutDst;
using LayoutBInL0QK = typename CopyL1ToL0BQK::LayoutDst;
using LayoutCInL0QK = layout::zN;

// 对齐辅助类
using L1AAlignHelperQK = Gemm::helper::L1AlignHelper<ElementQ, LayoutQ>;
using L1BAlignHelperQK = Gemm::helper::L1AlignHelper<ElementK, LayoutK>;

// 常量定义
static constexpr uint32_t STAGES_QK = 2;
static constexpr uint32_t L1A_SIZE_QK = L1TileShape::M * L1TileShape::K * sizeof(ElementQ);
static constexpr uint32_t L1B_SIZE_QK = L1TileShape::N * L1TileShape::K * sizeof(ElementK);
static constexpr uint32_t L0A_SIZE_QK = ArchTag::L0A_SIZE;
static constexpr uint32_t L0B_SIZE_QK = ArchTag::L0B_SIZE;
static constexpr uint32_t L0C_SIZE_QK = ArchTag::L0C_SIZE;
static constexpr uint32_t L0A_PINGPONG_BUF_SIZE_QK = L0A_SIZE_QK / STAGES_QK;
static constexpr uint32_t L0B_PINGPONG_BUF_SIZE_QK = L0B_SIZE_QK / STAGES_QK;
static constexpr uint32_t L0C_PINGPONG_BUF_SIZE_QK = L0C_SIZE_QK / STAGES_QK;
static constexpr uint32_t EMBED_SPLIT_SIZE_QK = 128;
static constexpr uint32_t EMBED_SPLIT_LOOP_QK = 5;
```

**关键点**:
- `TileMmad`需要4个模板参数，最后一个`BiasType`设为`void`
- 所有常量需要添加`_QK`后缀以避免命名冲突
- Layout类型从TileCopy的类型别名中提取

---

### 步骤4: 在operator()中分配Buffer和创建Tile API对象

**位置**: `mla_kernel.cpp` 第216-240行（在`operator()<AscendC::AIC>`函数中）

**修改前**:
```cpp
BlockMmadQK blockMmadQK(resource);  // ← 移除
BlockMmadPV blockMmadPV(resource);
```

**修改后**:
```cpp
// BlockMmadQK is opened - allocate L1 and L0 buffers directly
auto l1ATensorQK = resource.l1Buf.template GetBufferByByte<ElementQ>(0);
AscendC::LocalTensor<ElementK> l1BTensorQK[STAGES_QK];
AscendC::LocalTensor<ElementQ> l0ATensorQK[STAGES_QK];
AscendC::LocalTensor<ElementK> l0BTensorQK[STAGES_QK];
AscendC::LocalTensor<ElementAccumulatorQK> l0CTensorQK[STAGES_QK];

for (uint32_t i = 0; i < STAGES_QK; i++) {
    l1BTensorQK[i] = resource.l1Buf.template GetBufferByByte<ElementK>(
        L1A_SIZE_QK + L1B_SIZE_QK * i);
    l0ATensorQK[i] = resource.l0ABuf.template GetBufferByByte<ElementQ>(
        L0A_PINGPONG_BUF_SIZE_QK * i);
    l0BTensorQK[i] = resource.l0BBuf.template GetBufferByByte<ElementK>(
        L0B_PINGPONG_BUF_SIZE_QK * i);
    l0CTensorQK[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulatorQK>(
        L0C_PINGPONG_BUF_SIZE_QK * i);
}

// Create Tile API objects for QK
CopyGmToL1AQK copyGmToL1AQK;
CopyGmToL1BQK copyGmToL1BQK;
CopyL1ToL0AQK copyL1ToL0AQK;
CopyL1ToL0BQK copyL1ToL0BQK;
CopyL0CToGmQK copyL0CToGmQK;
TileMmadQK tileMmadQK;

BlockMmadPV blockMmadPV(resource);
```

**关键点**:
- L1 Buffer: 一个A buffer + STAGES个B buffer（ping-pong）
- L0 Buffer: STAGES个A/B/C buffer（ping-pong）
- 所有Tile API对象在函数中创建（不是类成员）

---

### 步骤5: 替换blockMmadQK()调用为Tile API实现

**位置**: `mla_kernel.cpp` 第340-470行（在循环中）

**修改前**:
```cpp
blockMmadQK(
    gQ[gQOffset], gQRope[gQRopeOffset], gK[kvOffset], gKRope[kvOffsetRope], 
    gS[gSOffset], layoutQ, layoutQRope, layoutK, layoutKRope, layoutS, 
    actualBlockShapeQK, qShapeSingleNd, qHeads, nIdx
);
```

**修改后**: 完整的Tile API实现（见下方详细代码）

**详细实现**:

```cpp
// ========== BlockMmadQK opened - direct Tile API usage ==========
uint32_t rowNum = actualBlockShapeQK.m();
uint32_t kSeqTile = actualBlockShapeQK.n();
uint32_t embed = layoutK.shape(0);
uint32_t embedRope = layoutKRope.shape(0);
uint32_t embedCat = actualBlockShapeQK.k();
uint32_t embedSplitSize = EMBED_SPLIT_SIZE_QK;
uint32_t embedSplitLoopK = EMBED_SPLIT_LOOP_QK;
uint32_t curHeadNum = qShapeSingleNd.row();
uint32_t tokenNumPerHead = rowNum / curHeadNum;
uint32_t kSeqTileRound = RoundUp<L1BAlignHelperQK::N_ALIGNED>(kSeqTile);
uint32_t rowNumRound = RoundUp<L1AAlignHelperQK::M_ALIGNED>(rowNum);
uint32_t l1KvPingPongFlag = nIdx % 2;

// 1. Copy Q and QRope to L1 (only on first iteration)
if (nIdx == 0) {
    // Copy Q to L1
    auto layoutASingleNd = layoutQ.GetTileLayout(MakeCoord(curHeadNum, embed));
    LayoutAInL1QK layoutAInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embed);
    copyGmToL1AQK(
        l1ATensorQK, gQ[gQOffset],
        layoutAInL1, layoutASingleNd,
        tokenNumPerHead, qHeads * embed, tokenNumPerHead, BLOCK_SIZE, rowNumRound
    );

    // Copy QRope to L1
    auto layoutARopeSingleNd = layoutQRope.GetTileLayout(MakeCoord(curHeadNum, embedRope));
    LayoutAInL1QK layoutARopeInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embedRope);
    copyGmToL1AQK(
        l1ATensorQK[rowNumRound * embed], gQRope[gQRopeOffset],
        layoutARopeInL1, layoutARopeSingleNd,
        tokenNumPerHead, qHeads * embedRope, tokenNumPerHead, BLOCK_SIZE, rowNumRound
    );
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
}

// 2. Copy K to L1
AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag);
LayoutBInL1QK layoutBInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embed, kSeqTile);
copyGmToL1BQK(l1BTensorQK[l1KvPingPongFlag], gK[kvOffset], layoutBInL1, layoutK);
AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);

// 3. Copy KRope to L1
AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
LayoutBInL1QK layoutBRopeInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embedRope, kSeqTile);
copyGmToL1BQK(
    l1BTensorQK[l1KvPingPongFlag][kSeqTileRound * embed], 
    gKRope[kvOffsetRope], 
    layoutBRopeInL1, 
    layoutKRope
);
AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);

// 4. Embed dimension split loop (5 iterations)
for (uint32_t embedSplitIdx = 0; embedSplitIdx < embedSplitLoopK; embedSplitIdx++) {
    uint32_t l0ABPingPongFlag = embedSplitIdx % 2;
    if (embedSplitIdx == embedSplitLoopK - 1) {
        embedSplitSize = embedRope;
    }
    
    // Copy Q from L1 to L0A
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
    LayoutAInL1QK layoutACatInL1 = LayoutAInL1QK::template MakeLayout<ElementQ>(rowNum, embedCat);
    LayoutAInL0QK layoutACatInL0 = LayoutAInL0QK::template MakeLayout<ElementQ>(rowNum, embedSplitSize);
    copyL1ToL0AQK(
        l0ATensorQK[l0ABPingPongFlag], 
        l1ATensorQK[embedSplitIdx * rowNumRound * EMBED_SPLIT_SIZE_QK],
        layoutACatInL0, 
        layoutACatInL1
    );
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);

    // Wait for K data ready
    if (embedSplitIdx == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);
    } else if (embedSplitIdx == embedSplitLoopK - 1) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);
    }
    
    // Copy K from L1 to L0B
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
    LayoutBInL1QK layoutBCatInL1 = LayoutBInL1QK::template MakeLayout<ElementK>(embedCat, kSeqTile);
    LayoutBInL0QK layoutBCatInL0 = LayoutBInL0QK::template MakeLayout<ElementK>(embedSplitSize, kSeqTile);
    copyL1ToL0BQK(
        l0BTensorQK[l0ABPingPongFlag],
        l1BTensorQK[l1KvPingPongFlag][embedSplitIdx * kSeqTileRound * EMBED_SPLIT_SIZE_QK],
        layoutBCatInL0, 
        layoutBCatInL1
    );
    if (embedSplitIdx == embedSplitLoopK - 1) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
    
    // 5. Execute MMAD
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
    if (embedSplitIdx == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
    }
    
    tileMmadQK(
        l0CTensorQK[l1KvPingPongFlag], 
        l0ATensorQK[l0ABPingPongFlag], 
        l0BTensorQK[l0ABPingPongFlag],
        rowNumRound, 
        kSeqTile, 
        embedSplitSize, 
        embedSplitIdx == 0  // initC: true for first iteration, false for accumulation
    );
    
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
}

// 6. Copy result S from L0C to GM
AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
auto blockShape = MakeCoord(rowNum, kSeqTile);
auto layoutInL0C = LayoutCInL0QK::MakeLayoutInL0C(blockShape);
copyL0CToGmQK(gS[gSOffset], l0CTensorQK[l1KvPingPongFlag], layoutS, layoutInL0C);
AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
// ========== End of BlockMmadQK opened code ==========
```

**关键点**:
1. **Q和QRope的拷贝**: 仅在`nIdx == 0`时执行，因为Q在整个循环中不变
2. **K和KRope的拷贝**: 每次迭代都需要，使用ping-pong buffer
3. **Embed维度切分**: 5次循环，前4次处理embed（128），最后一次处理embedRope
4. **同步点**: 保持原有的Event同步逻辑，确保数据依赖正确
5. **MMAD初始化**: 第一次embed切分时`initC=true`，后续为`false`实现累加

---

### 步骤6: 修改模板实例化

**位置**: `mla_kernel.cpp` 第843-846行和第922-924行（在`MLAFp16`和`MLABf16`函数中）

**修改前**:
```cpp
// GEMM Block模块，实现Flash MLA的Q * K^T
using DispatchPolicyQK = Gemm::MmadAtlasA2MLAQK;
using QType = Gemm::GemmType<ElementQ, LayoutQ>;
using KType = Gemm::GemmType<ElementK, LayoutK>;
using SType = Gemm::GemmType<ElementS, LayoutS>;
using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShape, L0TileShape, QType, KType, SType>;

// ... 其他Block定义 ...

// Kernel level
using MLAKernel =
    MLAKernel<BlockMmadQK, BlockMmadPV, EpilogueMLASoftmax, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
```

**修改后**:
```cpp
// Epilogue Block模块，实现Flash MLA中当前S基块的softmax
// (移除了BlockMmadQK的定义)

// ... 其他Block定义保持不变 ...

// Kernel level - BlockMmadQK is opened, pass types directly instead
using MLAKernel =
    MLAKernel<ArchTag, L1TileShape, ElementQ, LayoutQ, ElementK, LayoutK, ElementS, LayoutS,
              BlockMmadPV, EpilogueMLASoftmax, EpilogueMLARescaleO, EpilogueMLAFDRescaleO>;
```

**关键点**:
- 移除了`BlockMmadQK`的类型定义
- 直接传递类型参数而不是Block组件
- 需要同时修改`MLAFp16`和`MLABf16`两个函数

---

## 四、关键注意事项

### 4.1 类型系统
- `TileMmad`需要4个模板参数：`ArchTag, AType, BType, BiasType`
- `BiasType`在QK矩阵乘中为`void`
- Layout类型从TileCopy的类型别名中提取，不是直接定义

### 4.2 内存管理
- L1 Buffer: 一个A buffer + STAGES个B buffer（ping-pong）
- L0 Buffer: STAGES个A/B/C buffer（ping-pong）
- Buffer分配在`operator()`函数中，不是类成员

### 4.3 同步逻辑
- 保持所有原有的Event同步点
- 使用ping-pong flag管理buffer切换
- 确保数据依赖正确（K数据就绪后才能使用）

### 4.4 Embed维度切分
- 5次循环：前4次处理embed（128），最后一次处理embedRope
- 第一次MMAD时`initC=true`，后续为`false`实现累加
- 需要正确处理embedCat（embed + embedRope）的拼接

### 4.5 命名规范
- 所有QK相关的类型和常量添加`_QK`后缀
- 避免与其他Block组件（如PV）的命名冲突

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

---

## 六、修改文件清单

### 6.1 主要修改文件
- `examples/19_mla/mla_kernel.cpp`
  - 添加Tile API头文件
  - 修改MLAKernel模板定义
  - 添加Tile API类型定义
  - 在operator()中实现Tile API调用
  - 修改模板实例化

### 6.2 不需要修改的文件
- `examples/19_mla/mla.cpp` - 只调用全局函数，不涉及模板实例化
- `examples/19_mla/mla_kernel_tp1_spec.cpp` - TP1特化版本，需要单独处理

---

## 七、打开前后对比

### 7.1 代码行数
- 打开前：BlockMmadQK调用约3行
- 打开后：Tile API实现约130行
- 增加：约127行代码

### 7.2 依赖关系
- 打开前：依赖`BlockMmadQK` Block组件
- 打开后：直接依赖Tile API，无Block层依赖

### 7.3 控制粒度
- 打开前：Block层封装，控制粒度粗
- 打开后：Tile层直接调用，控制粒度细

---

## 八、后续工作

### 8.1 其他Block组件
按照相同的模式，可以继续打开：
- `BlockMmadPV`
- `EpilogueMLASoftmax`
- `EpilogueMLARescaleO`
- `EpilogueMLAFDRescaleO`

### 8.2 TP1特化版本
`mla_kernel_tp1_spec.cpp`也需要按照相同方式进行打开。

---

## 九、总结

通过以上步骤，我们成功将`BlockMmadQK`从Block层打开到Tile层，实现了：

1. ✅ **完全移除BlockMmadQK依赖** - 模板参数和类型定义都不再依赖Block组件
2. ✅ **直接使用Tile API** - 在Kernel层直接调用TileCopy和TileMmad
3. ✅ **保持功能正确性** - 所有同步逻辑和数据依赖都得到保持
4. ✅ **代码结构清晰** - 通过注释明确标识打开后的代码段

这个打开过程为后续其他Block组件的打开提供了完整的参考模板。

