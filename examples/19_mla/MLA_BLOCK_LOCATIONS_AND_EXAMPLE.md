# MLA算子Block组件位置说明与打开示例

## 一、各Block组件在代码中的位置

### 1.1 BlockMmadQK (Q * K^T 矩阵乘)

#### 1.1.1 Block层实现位置
- **通用版本**: `include/catlass/gemm/block/block_mmad_mla_qk.hpp`
  - 行37-235: `BlockMmad<MmadAtlasA2MLAQK, ...>` 模板特化实现
  - 行113-219: `operator()` 函数，实现QK矩阵乘逻辑
  
- **TP1特化版本**: `include/catlass/gemm/block/block_mmad_mla_qk_tp1_spec.hpp`
  - TP1架构的特殊优化版本

#### 1.1.2 Kernel层调用位置
- **文件**: `examples/19_mla/mla_kernel.cpp`
  - 行181: BlockMmadQK对象实例化
  - 行280-283: 在AIC核心的`operator()<AscendC::AIC>`中调用
    ```cpp
    blockMmadQK(
        gQ[gQOffset], gQRope[gQRopeOffset], gK[kvOffset], gKRope[kvOffsetRope], 
        gS[gSOffset], layoutQ, layoutQRope, layoutK, layoutKRope, layoutS, 
        actualBlockShapeQK, qShapeSingleNd, qHeads, nIdx
    );
    ```

- **TP1特化版本调用**: `examples/19_mla/mla_kernel_tp1_spec.cpp`
  - 行188: 实例化
  - 行245-248, 320-323: 调用位置

#### 1.1.3 关键代码段
- **Block层关键逻辑** (`block_mmad_mla_qk.hpp`):
  - 行136-153: Q和QRope的GM->L1拷贝（仅在nIdx==0时执行）
  - 行156-166: K和KRope的GM->L1拷贝
  - 行168-210: Embed维度切分循环（EMBED_SPLIT_LOOP=5），包含L1->L0拷贝和MMAD
  - 行205-207: TileMmad调用
  - 行212-217: L0C->GM拷贝

### 1.2 BlockMmadPV (P * V 矩阵乘)

#### 1.2.1 Block层实现位置
- **通用版本**: `include/catlass/gemm/block/block_mmad_mla_pv.hpp`
  - 行38-235: `BlockMmad<MmadAtlasA2MLAPV, ...>` 模板特化实现
  
- **TP1特化版本**: `include/catlass/gemm/block/block_mmad_mla_pv_tp1_spec.hpp`

#### 1.2.2 Kernel层调用位置
- **文件**: `examples/19_mla/mla_kernel.cpp`
  - 行182: BlockMmadPV对象实例化
  - 行300-303: 在AIC核心中调用
    ```cpp
    blockMmadPV(
        gP[gPOffset], gOTmp[gOTmpOffset], layoutP, layoutV, layoutOTmp, 
        actualBlockShapePV, nIdx, softmaxReady
    );
    ```

#### 1.2.3 关键代码段
- **Block层关键逻辑**:
  - Embed维度切分循环（EMBED_SPLIT_LOOP=4）
  - 与softmax的同步逻辑（通过softmaxReady标志）
  - P和V的GM->L1拷贝
  - L1->L0拷贝和MMAD
  - L0C->GM拷贝

### 1.3 EpilogueMLASoftmax (Online Softmax)

#### 1.3.1 Block层实现位置
- **通用版本**: `include/catlass/epilogue/block/block_epilogue_mla_softmax.hpp`
  - 行28-443: `BlockEpilogue<EpilogueAtlasA2MLASoftmax, ...>` 实现
  
- **TP1特化版本**: `include/catlass/epilogue/block/block_epilogue_mla_tp1_softmax.hpp`

#### 1.3.2 Kernel层调用位置
- **文件**: `examples/19_mla/mla_kernel.cpp`
  - 行393: EpilogueMLASoftmax对象实例化
  - 行479-482: 在AIV核心的`operator()<AscendC::AIV>`中调用
    ```cpp
    epilogueMLASoftmax(
        gP[gmOffsetP], gS[gmOffsetS], layoutP, layoutS, actualBlockShapeQK, 
        nIdx, qHeadSplitSizeActual, softmaxPingPongFlag, glFlag
    );
    ```

#### 1.3.3 关键代码段
- **Block层关键逻辑**:
  - 行118-151: ReduceSumRepeatM（行方向求和）
  - 行153-200: Softmax计算主循环
  - 行202-250: Online softmax更新逻辑
  - GM->UB和UB->GM的拷贝操作

### 1.4 EpilogueMLARescaleO (O基块更新)

#### 1.4.1 Block层实现位置
- **通用版本**: `include/catlass/epilogue/block/block_epilogue_mla_rescale_o.hpp`
  
- **TP1特化版本**: `include/catlass/epilogue/block/block_epilogue_mla_tp1_rescale_o.hpp`

#### 1.4.2 Kernel层调用位置
- **文件**: `examples/19_mla/mla_kernel.cpp`
  - 行394: EpilogueMLARescaleO对象实例化
  - 行505-509: 在AIV核心中调用
    ```cpp
    epilogueMLARescaleO(
        gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gO[gmOffsetO], 
        gOCoreTmp[oFdOffset], gl[lOffset], layoutOTmp, layoutO, layoutUpdate, 
        actualBlockShapePV, nIdx, isLastNTile, qHeadSplitSizeActual, 
        rescaleOPingPongFlag, glFlag
    );
    ```

#### 1.4.3 关键代码段
- **Block层关键逻辑**:
  - Rescale计算（基于l和m值）
  - O更新逻辑（O = O + OUpdate）
  - 多核Flash Decoding支持
  - 最后一块的特殊处理

### 1.5 EpilogueMLAFDRescaleO (Flash Decoding)

#### 1.5.1 Block层实现位置
- **实现文件**: `include/catlass/epilogue/block/block_epilogue_mla_fd_rescale_o.hpp`
  - 仅有一个版本（无TP1特化）

#### 1.5.2 Kernel层调用位置
- **文件**: `examples/19_mla/mla_kernel.cpp`
  - 行535: EpilogueMLAFDRescaleO对象实例化（仅在kvSplitCoreNum != 1时）
  - 行571-575: 在AIV核心的Flash Decoding部分调用
    ```cpp
    epilogueMLAFDRescaleO(
        gO[oAddr + loopIdxInBatch * headsProcess * embed],
        gOCoreTmp[oFdOffset * kvSplitCoreNum + loopIdxInBatch * headsProcess * kvSplitCoreNum * embed],
        gl[lOffset + loopIdxInBatch * headsProcess * kvSplitCoreNum], 
        actualHeads, headsProcess, embed
    );
    ```

#### 1.5.3 关键代码段
- **Block层关键逻辑**:
  - 多核数据聚合逻辑
  - Flash Decoding算法实现
  - 向量化类型转换

## 二、Tile层API位置

### 2.1 Gemm Tile API
- **TileMmad**: `include/catlass/gemm/tile/tile_mmad.hpp`
  - 行31-70: `TileMmad` 结构体实现
  - 行43-70: `operator()` 函数，执行L0 Buffer上的矩阵乘运算

- **TileCopy**: `include/catlass/gemm/tile/tile_copy.hpp`
  - 行46-70: `TileCopy` 结构体，定义各种拷贝操作类型别名
  - `CopyGmToL1A`: `include/catlass/gemm/tile/copy_gm_to_l1.hpp`
  - `CopyGmToL1B`: `include/catlass/gemm/tile/copy_gm_to_l1.hpp`
  - `CopyL1ToL0A`: `include/catlass/gemm/tile/copy_l1_to_l0a.hpp`
  - `CopyL1ToL0B`: `include/catlass/gemm/tile/copy_l1_to_l0b.hpp`
  - `CopyL0CToGm`: `include/catlass/gemm/tile/copy_l0c_to_gm.hpp`

### 2.2 Epilogue Tile API
- **CopyGm2Ub**: `include/catlass/epilogue/tile/tile_copy.hpp`
- **CopyUb2Gm**: `include/catlass/epilogue/tile/tile_copy.hpp`

## 三、BlockMmadQK打开示例

以下示例展示如何在Kernel层直接使用Tile API替代BlockMmadQK：

### 3.1 类型定义和资源分配

```cpp
// 在MLAKernel类中添加Tile API类型定义
template <class BlockMmadQK, ...>
class MLAKernel {
    // ... 现有类型定义 ...
    
    // 添加Tile API类型别名
    using ArchTag = typename BlockMmadQK::ArchTag;
    using ElementQ = typename BlockMmadQK::ElementA;
    using ElementK = typename BlockMmadQK::ElementB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using LayoutS = typename BlockMmadQK::LayoutC;
    
    // Tile API类型
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    
    using TileCopyQK = Gemm::Tile::TileCopy<ArchTag, QType, KType, SType>;
    using TileMmadQK = Gemm::Tile::TileMmad<ArchTag, QType, KType>;
    
    using CopyGmToL1A = typename TileCopyQK::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopyQK::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopyQK::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopyQK::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopyQK::CopyL0CToGm;
    
    using ElementAccumulator = typename Gemm::helper::ElementAccumulatorSelector<ElementQ, ElementK>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;
    
    // 常量定义
    static constexpr uint32_t STAGES = 2;
    static constexpr uint32_t L1A_SIZE = 128 * 576 * sizeof(ElementQ);  // M * K
    static constexpr uint32_t L1B_SIZE = 128 * 576 * sizeof(ElementK);   // N * K
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_SIZE / STAGES;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t EMBED_SPLIT_SIZE = 128;
    static constexpr uint32_t EMBED_SPLIT_LOOP = 5;
    
private:
    // L1和L0 Buffer（在operator()中分配）
    // Tile API对象（在operator()中创建）
};
```

### 3.2 在AIC核心中实现BlockMmadQK逻辑

```cpp
template <>
CATLASS_DEVICE void operator()<AscendC::AIC>(Params const &params) {
    // ... 现有初始化代码 ...
    
    // 分配L1和L0 Buffer
    auto l1ATensor = resource.l1Buf.template GetBufferByByte<ElementQ>(0);
    AscendC::LocalTensor<ElementK> l1BTensor[STAGES];
    AscendC::LocalTensor<ElementQ> l0ATensor[STAGES];
    AscendC::LocalTensor<ElementK> l0BTensor[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[STAGES];
    
    for (uint32_t i = 0; i < STAGES; i++) {
        l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementK>(
            L1A_SIZE + L1B_SIZE * i);
        l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementQ>(
            L0A_PINGPONG_BUF_SIZE * i);
        l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementK>(
            L0B_PINGPONG_BUF_SIZE * i);
        l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(
            L0C_PINGPONG_BUF_SIZE * i);
    }
    
    // 创建Tile API对象
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;
    TileMmadQK tileMmad;
    
    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementQ, LayoutQ>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementK, LayoutK>;
    
    // ... 现有循环代码 ...
    
    // 在循环中替换blockMmadQK调用
    for (uint32_t nIdx = 0; nIdx < nLoop + 1; nIdx++) {
        if (nIdx != nLoop) {
            // ... 现有参数计算代码 ...
            
            uint32_t rowNum = actualBlockShapeQK.m();
            uint32_t kSeqTile = actualBlockShapeQK.n();
            uint32_t embed = layoutK.shape(0);
            uint32_t embedRope = layoutKRope.shape(0);
            uint32_t embedCat = actualBlockShapeQK.k();
            uint32_t embedSplitSize = EMBED_SPLIT_SIZE;
            uint32_t embedSplitLoopK = EMBED_SPLIT_LOOP;
            uint32_t curHeadNum = qShapeSingleNd.row();
            uint32_t tokenNumPerHead = rowNum / curHeadNum;
            uint32_t kSeqTileRound = RoundUp<L1BAlignHelper::N_ALIGNED>(kSeqTile);
            uint32_t rowNumRound = RoundUp<L1AAlignHelper::M_ALIGNED>(rowNum);
            uint32_t l1KvPingPongFlag = nIdx % 2;
            
            // ========== 替换BlockMmadQK的开始 ==========
            
            // 1. 第一次迭代时，拷贝Q和QRope到L1
            if (nIdx == 0) {
                // Copy Q to L1
                auto layoutASingleNd = layoutQ.GetTileLayout(MakeCoord(curHeadNum, embed));
                LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementQ>(rowNum, embed);
                copyGmToL1A(
                    l1ATensor, gQ[gQOffset],
                    layoutAInL1, layoutASingleNd,
                    tokenNumPerHead, qHeads * embed, tokenNumPerHead, BLOCK_SIZE, rowNumRound
                );
                
                // Copy QRope to L1
                auto layoutARopeSingleNd = layoutQRope.GetTileLayout(MakeCoord(curHeadNum, embedRope));
                LayoutAInL1 layoutARopeInL1 = LayoutAInL1::template MakeLayout<ElementQ>(rowNum, embedRope);
                copyGmToL1A(
                    l1ATensor[rowNumRound * embed], gQRope[gQRopeOffset],
                    layoutARopeInL1, layoutARopeSingleNd,
                    tokenNumPerHead, qHeads * embedRope, tokenNumPerHead, BLOCK_SIZE, rowNumRound
                );
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            
            // 2. 拷贝K到L1
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag);
            LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementK>(embed, kSeqTile);
            copyGmToL1B(l1BTensor[l1KvPingPongFlag], gK[kvOffset], layoutBInL1, layoutK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);
            
            // 3. 拷贝KRope到L1
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
            LayoutBInL1 layoutBRopeInL1 = LayoutBInL1::template MakeLayout<ElementK>(embedRope, kSeqTile);
            copyGmToL1B(
                l1BTensor[l1KvPingPongFlag][kSeqTileRound * embed], 
                gKRope[kvOffsetRope], 
                layoutBRopeInL1, 
                layoutKRope
            );
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);
            
            // 4. Embed维度切分循环
            for (uint32_t embedSplitIdx = 0; embedSplitIdx < embedSplitLoopK; embedSplitIdx++) {
                uint32_t l0ABPingPongFlag = embedSplitIdx % 2;
                if (embedSplitIdx == embedSplitLoopK - 1) {
                    embedSplitSize = embedRope;
                }
                
                // Copy Q from L1 to L0A
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                LayoutAInL1 layoutACatInL1 = LayoutAInL1::template MakeLayout<ElementQ>(rowNum, embedCat);
                LayoutAInL0 layoutACatInL0 = LayoutAInL0::template MakeLayout<ElementQ>(rowNum, embedSplitSize);
                copyL1ToL0A(
                    l0ATensor[l0ABPingPongFlag], 
                    l1ATensor[embedSplitIdx * rowNumRound * EMBED_SPLIT_SIZE],
                    layoutACatInL0, 
                    layoutACatInL1
                );
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);
                
                // 等待K数据就绪
                if (embedSplitIdx == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag);
                } else if (embedSplitIdx == embedSplitLoopK - 1) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KvPingPongFlag + 2);
                }
                
                // Copy K from L1 to L0B
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
                LayoutBInL1 layoutBCatInL1 = LayoutBInL1::template MakeLayout<ElementK>(embedCat, kSeqTile);
                LayoutBInL0 layoutBCatInL0 = LayoutBInL0::template MakeLayout<ElementK>(embedSplitSize, kSeqTile);
                copyL1ToL0B(
                    l0BTensor[l0ABPingPongFlag],
                    l1BTensor[l1KvPingPongFlag][embedSplitIdx * kSeqTileRound * EMBED_SPLIT_SIZE],
                    layoutBCatInL0, 
                    layoutBCatInL1
                );
                if (embedSplitIdx == embedSplitLoopK - 1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KvPingPongFlag + 2);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
                
                // 5. 执行MMAD
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0ABPingPongFlag + 2);
                if (embedSplitIdx == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
                }
                
                tileMmad(
                    l0CTensor[l1KvPingPongFlag], 
                    l0ATensor[l0ABPingPongFlag], 
                    l0BTensor[l0ABPingPongFlag],
                    rowNumRound, 
                    kSeqTile, 
                    embedSplitSize, 
                    embedSplitIdx == 0  // initC: 第一次初始化，后续累加
                );
                
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2);
            }
            
            // 6. 拷贝结果S从L0C到GM
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l1KvPingPongFlag);
            auto blockShape = MakeCoord(rowNum, kSeqTile);
            auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(blockShape);
            copyL0CToGm(gS[gSOffset], l0CTensor[l1KvPingPongFlag], layoutS, layoutInL0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l1KvPingPongFlag);
            
            // ========== 替换BlockMmadQK的结束 ==========
            
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
        }
        
        // ... 后续PV计算代码 ...
    }
    
    // ... 现有同步代码 ...
}
```

### 3.3 关键要点说明

1. **内存分配**: 在`operator()`函数开始时分配L1和L0 Buffer，而不是在类成员中
2. **Tile API对象**: 在函数中创建Tile API对象实例
3. **同步点**: 保持原有的Event同步逻辑，确保数据依赖正确
4. **Ping-pong Buffer**: 使用`l1KvPingPongFlag`和`l0ABPingPongFlag`管理ping-pong buffer
5. **Embed切分**: 保持原有的5次循环切分逻辑
6. **初始化标志**: TileMmad的`initC`参数在第一次embed切分时为true，后续为false实现累加

### 3.4 与Block层的对比

| 功能 | Block层 | Tile层（打开后） |
|------|---------|------------------|
| 内存管理 | Block内部管理 | Kernel层显式管理 |
| 同步逻辑 | Block内部处理 | Kernel层显式处理 |
| 代码位置 | `block_mmad_mla_qk.hpp` | `mla_kernel.cpp` |
| 灵活性 | 封装度高 | 更细粒度控制 |
| 复用性 | 高 | 需要重复实现 |

## 四、总结

通过以上示例，可以看到：

1. **位置明确**: 每个Block组件都有明确的实现位置和调用位置
2. **打开方式**: 通过在Kernel层直接使用Tile API，可以打开Block层的封装
3. **关键逻辑**: 需要保持原有的同步、内存管理和ping-pong buffer策略
4. **注意事项**: 打开后需要显式管理所有内存和同步点，代码量会增加，但控制更灵活



