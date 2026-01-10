# BlockMmadPV Tile级别接口实现说明

## 一、实现概述

本文档说明如何将BlockMmadPV从Block级别接口改为Tile级别接口实现，参考BlockMmadQK的实现方式。

## 二、主要实现内容

### 2.1 Tile API类型定义

在`MLAKernel`类中添加了BlockMmadPV的Tile API类型定义：

```cpp
// Tile API types for BlockMmadPV (opened)
using PTypePV = Gemm::GemmType<ElementP, LayoutP>;
using VTypePV = Gemm::GemmType<ElementV, LayoutV>;
using OTmpTypePV = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
using TileCopyPV = Gemm::Tile::TileCopy<ArchTag, PTypePV, VTypePV, OTmpTypePV>;
using TileMmadPV = Gemm::Tile::TileMmad<ArchTag, PTypePV, VTypePV, void>;

// Copy操作类型
using CopyGmToL1APV = typename TileCopyPV::CopyGmToL1A;
using CopyGmToL1BPV = typename TileCopyPV::CopyGmToL1B;
using CopyL1ToL0APV = typename TileCopyPV::CopyL1ToL0A;
using CopyL1ToL0BPV = typename TileCopyPV::CopyL1ToL0B;
using CopyL0CToGmPV = typename TileCopyPV::CopyL0CToGm;
```

### 2.2 L1 Buffer分配

为了避免与QK的L1 buffer地址冲突，PV的L1 buffer从QK buffer之后开始分配：

```cpp
// BlockMmadPV的L1 buffer分配（在QK buffer之后，避免地址冲突）
uint32_t l1BufAddrStartPV = L1A_SIZE_QK + L1B_SIZE_QK * STAGES_QK;

// PV双缓冲Buffer分配
auto l1ATensorPV = resource.l1Buf.template GetBufferByByte<ElementP>(
    l1BufAddrStartPV + L1A_SIZE_PV + L1B_SIZE_PV * STAGES_PV);
AscendC::LocalTensor<ElementV> l1BTensorPV[STAGES_PV];
// ... 其他buffer分配
```

### 2.3 V矩阵加载

添加了V矩阵从GM到L1的加载逻辑：

```cpp
// Load V from GM to L1 (V和K共享相同的存储位置，但需要单独加载到PV的L1 buffer)
AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1VPingPongFlag);
LayoutBInL1PV layoutVInL1PV = LayoutBInL1PV::template MakeLayout<ElementV>(vSeqTilePV, embedPV);
copyGmToL1BPV(l1BTensorPV[l1VPingPongFlag], gV[kvOffsetV], layoutVInL1PV, layoutV);
AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1VPingPongFlag);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1VPingPongFlag);
```

### 2.4 PV矩阵乘实现

实现了完整的PV矩阵乘Tile级别代码，包括：
1. V矩阵从L1到L0B的拷贝（embed维度切分）
2. P矩阵从GM到L1，然后从L1到L0A的拷贝
3. MMAD计算
4. 结果从L0C到GM的拷贝

## 三、与BlockMmadQK的主要区别

### 3.1 数据加载顺序

**BlockMmadQK:**
- Q和QRope在第一次迭代时从GM加载到L1（nIdx == 0）
- K和KRope在每个nIdx迭代时从GM加载到L1
- 使用embed维度切分循环（EMBED_SPLIT_LOOP = 5）

**BlockMmadPV:**
- V矩阵在每个nIdx迭代时从GM加载到L1（在embed split loop之前）
- P矩阵在embed split loop的第一个迭代时从GM加载到L1（embedSplitIdx == 0）
- 使用embed维度切分循环（EMBED_SPLIT_LOOP = 4）

### 3.2 同步点

**BlockMmadQK:**
- 不需要等待其他核心的计算结果
- 主要使用硬件事件同步（MTE1_MTE2, M_MTE1等）

**BlockMmadPV:**
- **需要等待softmax完成**：`Arch::CrossCoreWaitFlag(softmaxReady)`
- 这是关键的区别，因为P矩阵是softmax的输出，必须等待softmax计算完成
- 使用硬件事件同步和跨核同步

### 3.3 Layout差异

**BlockMmadQK:**
- Q和QRope需要拼接（embed + embedRope）
- K和KRope需要拼接

**BlockMmadPV:**
- P矩阵已经是softmax的输出，不需要拼接
- V矩阵的layout在L1中是(vSeqTile, embed)，在GM中是(embed, vSeqTile)

### 3.4 Embed切分循环

**BlockMmadQK:**
- EMBED_SPLIT_LOOP = 5（处理embed + embedRope）
- 最后一个迭代处理embedRope部分

**BlockMmadPV:**
- EMBED_SPLIT_LOOP = 4（只处理embed）
- 所有迭代处理相同大小的embed切分

### 3.5 L1 Buffer管理

**BlockMmadQK:**
- L1A buffer：单缓冲（Q和QRope拼接存储）
- L1B buffer：双缓冲（K和KRope）

**BlockMmadPV:**
- L1A buffer：单缓冲（P矩阵）
- L1B buffer：双缓冲（V矩阵）

## 四、同步考虑

### 4.1 必须的同步点

1. **等待softmax完成**（关键同步点）：
   ```cpp
   Arch::CrossCoreWaitFlag(softmaxReady);
   ```
   - 这是跨核同步，因为softmax在AIV核心计算，PV在AIC核心计算
   - 必须等待softmax完成才能开始PV计算

2. **V矩阵加载同步**：
   ```cpp
   AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1VPingPongFlag);
   // ... 加载V矩阵 ...
   AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1VPingPongFlag);
   AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1VPingPongFlag);
   ```
   - 确保V矩阵加载完成后再开始embed split loop

3. **P矩阵加载同步**：
   ```cpp
   AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
   // ... 加载P矩阵 ...
   AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
   AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
   ```
   - 使用EVENT_ID7确保P矩阵加载完成

4. **L0 Buffer同步**：
   - L0A和L0B的ping-pong buffer管理
   - L0C的ping-pong buffer管理
   - 使用硬件事件确保数据就绪

### 4.2 与BlockMmadQK的同步差异

**BlockMmadQK不需要的同步：**
- 不需要跨核同步（QK计算是独立的）
- 不需要等待其他计算阶段的结果

**BlockMmadPV需要的额外同步：**
- **跨核同步**：必须等待softmax完成（`CrossCoreWaitFlag(softmaxReady)`）
- 这是最重要的区别，因为PV计算依赖于softmax的输出

### 4.3 同步顺序

正确的同步顺序：
1. 等待softmax完成（跨核同步）
2. 加载P矩阵到L1（等待EVENT_ID7）
3. 加载V矩阵到L1（等待MTE1_MTE2）
4. 在embed split loop中：
   - 等待L0B buffer可用
   - 拷贝V从L1到L0B
   - 拷贝P从L1到L0A（仅在第一个迭代）
   - 等待L0A和L0B数据就绪
   - 执行MMAD
   - 拷贝结果从L0C到GM

## 五、关键实现细节

### 5.1 V矩阵的Layout转换

V矩阵在GM中的layout是RowMajor (embed, vSeqTile)，但在L1中的layout是(vSeqTile, embed)：

```cpp
// GM中的layout
LayoutV layoutV(embed, vSeqTile);

// L1中的layout
LayoutBInL1PV layoutVInL1PV = LayoutBInL1PV::template MakeLayout<ElementV>(vSeqTilePV, embedPV);
```

### 5.2 Embed切分的Offset计算

V矩阵在L1中按照embed维度切分存储：

```cpp
l1BTensorPV[l1VPingPongFlag][embedSplitIdx * vSeqTileRoundPV * EMBED_SPLIT_SIZE_PV]
```

### 5.3 Ping-Pong Buffer管理

- L1B buffer：使用pvPingPongFlag进行双缓冲
- L0A buffer：使用pvPingPongFlag进行双缓冲
- L0B buffer：使用(embedSplitIdx + 1) % 2进行双缓冲
- L0C buffer：使用(nIdx + embedSplitIdx) % 2进行双缓冲

## 六、总结

BlockMmadPV的Tile级别实现与BlockMmadQK的主要区别：

1. **必须等待softmax完成**：这是最重要的区别，需要跨核同步
2. **V矩阵需要单独加载**：V矩阵从GM加载到PV专用的L1 buffer
3. **P矩阵加载时机**：P矩阵在embed split loop的第一个迭代时加载
4. **Embed切分循环次数**：PV使用4次循环，QK使用5次循环
5. **L1 Buffer地址管理**：PV的L1 buffer必须从QK buffer之后开始，避免地址冲突

这些区别确保了PV计算能够正确等待softmax的输出，并正确管理内存和同步。
