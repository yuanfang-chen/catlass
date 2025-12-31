/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_SPARSE_TLA_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_SPARSE_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm/tile/tbuf_pool_l0_default.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

template <
    class ArchTag_,
    bool ENABLE_UNIT_FLAG_,
    class L1TileShape_,
    class L0TileShape_,
    class ElementA_,
    class ElementB_,
    class ElementC_,
    class ElementBias_,
    class TileCopy_
>
struct BlockMmadSparseTla <
    SparseMatmulMultiBlockOnKAxis<ArchTag_, ENABLE_UNIT_FLAG_>,
    L1TileShape_,
    L0TileShape_,
    ElementA_,
    ElementB_,
    ElementC_,
    ElementBias_,
    TileCopy_
> {
public:
    using DispatchPolicy = SparseMatmulMultiBlockOnKAxis<ArchTag_, ENABLE_UNIT_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1Shape = L1TileShape_;
    using L0Shape = L0TileShape_;
    using ElementA = ElementA_;
    using LayoutA = typename TileCopy_::LayoutA;
    using ElementB = ElementB_;
    using LayoutB = typename TileCopy_::LayoutB;
    using ElementC = ElementC_;
    using LayoutC = typename TileCopy_::LayoutC;
    using ElementSparseIndex = uint8_t;
    using ElementAccumulator = typename TileCopy_::ElementAccumulator;

    using CopyA1ToA2 = typename TileCopy_::CopyA1ToA2;
    using CopyB1ToB2 = typename TileCopy_::CopyB1ToB2;

    using L1ALayout = detail::TagToLayout_t<ElementA, layout::zN>;
    using L1BLayout = detail::TagToLayout_t<ElementB, layout::zN>;
    using L1IdxLayout = detail::TagToLayout_t<int32_t, layout::zN>; // sparse index fractal 16*8
    using L0ALayout = detail::TagToLayout_t<ElementA, layout::zZ>;
    using L0BLayout = detail::TagToLayout_t<ElementB, layout::nZ>;
    using L0IdxLayout = detail::TagToLayout_t<uint8_t, layout::nZ>;
    using L0CLayout = tla::Layout<tla::Shape<tla::Shape<tla::Int<16>, int>, // L0c fractalsize fixed 16x16
                                                tla::Shape<tla::Int<16>, int>>,
                                     tla::Stride<tla::Stride<tla::Int<16>, tla::_256>, tla::Stride<tla::Int<1>, int>>>;

    using L1ATlaTensor = tla::Tensor<AscendC::LocalTensor<ElementA>, L1ALayout,
                                      tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::GM>;
    using L1BTlaTensor = tla::Tensor<AscendC::LocalTensor<ElementB>, L1BLayout,
                                      tla::Coord<tla::_0, tla::_0>, AscendC::TPosition::GM>;

    static constexpr uint16_t LIMIT_MNSIZE = 10;
    static constexpr uint16_t ALIGN_NUM = 16;
    static constexpr int32_t DENSE_MATRIX_B_OFFSET = 2;
    static constexpr int32_t INDEX_MATRIX_OFFSET = 8;
    static constexpr int32_t SHARE_LENS_COUNT = 3;
    static constexpr auto L1_M = tla::get<0>(L1Shape{});
    static constexpr auto L1_N = tla::get<1>(L1Shape{});
    static constexpr auto L1_K = tla::get<2>(L1Shape{});
    static constexpr auto L0_M = tla::get<0>(L0Shape{});
    static constexpr auto L0_N = tla::get<1>(L0Shape{});
    static constexpr auto L0_K = tla::get<2>(L0Shape{});
    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;

    // L1 tile size
    static constexpr uint32_t L1A_TILE_SIZE = L1_M * L1_K * sizeof(ElementA);
    static constexpr uint32_t L1B_TILE_SIZE = L1_N * L1_K * sizeof(ElementB);
    // L0 tile size
    static constexpr uint32_t L0A_TILE_SIZE = L0_M * L0_K * sizeof(ElementA);
    static constexpr uint32_t L0B_TILE_SIZE = L0_K * L0_N * sizeof(ElementB);
    static constexpr uint32_t L0C_TILE_SIZE = L0_M * L0_N * sizeof(ElementAccumulator);

    static constexpr bool TRANS_A = tla::detail::isColumnMajor<LayoutA>::value;
    static constexpr bool TRANS_B = tla::detail::isColumnMajor<LayoutB>::value;

    // Check L1TileShape
    static_assert((L1A_TILE_SIZE + L1B_TILE_SIZE) * STAGES <= ArchTag::L1_SIZE,
        "L1TileShape exceeding the L1 space!");

    // Check L0TileShape
    static_assert(L0A_TILE_SIZE <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE <= ArchTag::L0C_SIZE, "L0TileShape exceeding the L0C space!");

    static_assert(L1_M == L0_M && L1_N == L0_N,
        "The situation where the basic blocks of L1 and L0 differ on the m and n axes is not supported yet");
    static_assert(L0_K <= L1_K, "L0TileShape::K cannot exceed L1TileShape::K");

    static_assert((std::is_same_v<ElementA, int8_t> && std::is_same_v<ElementB, int8_t> &&
                   std::is_same_v<ElementC, int32_t>), "Unsupported dtype");
    static_assert(tla::detail::isColumnMajor<LayoutB>::value, "Only support MatrixB transpose");

    CATLASS_DEVICE
    ~BlockMmadSparseTla()
    {
        End();
    }

    /**
    * @brief Initialization function
    * 
    * This function initializes the buffers and parameters required for matrix multiplication operations
    */
    CATLASS_DEVICE
    void Init()
    {
        constexpr static int32_t aL0MatrixByteSize =
            L0_M * L0_K * sizeof(ElementA);
        constexpr static int32_t bL0MatrixByteSize =
            L0_N * L0_K * sizeof(ElementB);
        constexpr static int32_t cMatrixByteSize =
            L0_M * L0_N * sizeof(ElementAccumulator);

        constexpr static int dbL0AFlag = (aL0MatrixByteSize * STAGES > ArchTag::L0A_SIZE) ? 1 : STAGES;
        constexpr static int dbL0BFlag = (bL0MatrixByteSize * STAGES > ArchTag::L0B_SIZE) ? 1 : STAGES;

        tbufPoolL0_.Init((dbL0AFlag - 1) & (dbL0BFlag - 1));
        AscendC::SetMMLayoutTransform(0);
        constexpr static int32_t aL1MatrixByteSize =
            L0_M * L1_K * sizeof(ElementA);
        constexpr static int32_t bL1MatrixByteSize =
            L0_N * L1_K * sizeof(ElementB);
        constexpr static int dbL1Flag =
            (aL1MatrixByteSize * STAGES + bL1MatrixByteSize * STAGES > ArchTag::L1_SIZE) ?
                1 :
                STAGES;

        auto tpipe = GetTPipePtr();
        uint32_t shareLens[3] = {static_cast<uint32_t>(GetL1UsedSize(dbL1Flag)), cMatrixByteSize, 0};
        InitShareBufStart(tpipe, 0, shareLens, SHARE_LENS_COUNT, 0); // 3: shareLens num

        tpipe->InitBuffer(qidL1A_, dbL1Flag, aL1MatrixByteSize);
        tpipe->InitBuffer(qidL1B_, dbL1Flag, bL1MatrixByteSize / DENSE_MATRIX_B_OFFSET);
        tpipe->InitBuffer(qidL1BIdx_, dbL1Flag, bL1MatrixByteSize / INDEX_MATRIX_OFFSET);
        tpipe->InitBuffer(qidL0C_, 1, cMatrixByteSize);

        InitShareBufEnd(tpipe);
    }

    /**
    * @brief Perform the matrix multiplication operations
    * @param [in] DstTensor: destination tensor type
    * @param [in] SrcATensor: matrix A source tensor type
    * @param [in] SrcBTensor: matrix B source tensor type
    * @param [in] SparseIdxTensor: the type of the sparse index tensor
    * @param [in] Shape: shape type
    * @param [in] c: destination tensor
    * @param [in] a: matrix A source tensor
    * @param [in] b: matrix B source tensor
    * @param [in] sparseIdx: the sparse index tensor
    * @param [in] actualShape: actual shape
    */
    template <class DstTensor, class SrcATensor, class SrcBTensor, class SparseIdxTensor, class Shape>
    CATLASS_DEVICE
    void IterateAll(DstTensor& c, const SrcATensor& a, const SrcBTensor& b,
                                      const SparseIdxTensor& sparseIdx, const Shape& actualShape)
    {
        using CopyCo1ToGm = typename TileCopy_::template CopyCo1ToGm<DstTensor>;
        CopyCo1ToGm copyCo1ToGm;

        int32_t mIter = CeilDiv(tla::get<0>(actualShape), L0_M);
        int32_t nIter = CeilDiv(tla::get<1>(actualShape), L0_N);
        int32_t kOuterIter = CeilDiv(tla::get<2>(actualShape), L1_K);
        int32_t tailBaseM = (tla::get<0>(actualShape) % L0_M) == 0 ? L0_M : (tla::get<0>(actualShape) % L0_M);
        int32_t tailBaseN = (tla::get<1>(actualShape) % L0_N) == 0 ? L0_N : (tla::get<1>(actualShape) % L0_N);
        int32_t tailBaseK = (tla::get<2>(actualShape) % L0_K) == 0 ? L0_K : (tla::get<2>(actualShape) % L0_K);
        int32_t tailL1K = (tla::get<2>(actualShape) % L1_K) == 0 ? L1_K : (tla::get<2>(actualShape) % L1_K);

        for (auto mIndex = 0; mIndex < mIter; ++mIndex) {
            for (auto nIndex = 0; nIndex < nIter; ++nIndex) {
                int mPartActual = (mIndex + 1 == mIter) ? tailBaseM : L0_M;
                int nPartActual = (nIndex + 1 == nIter) ? tailBaseN : L0_N;
                auto l0CLayout = tla::MakeLayout(
                    tla::MakeShape(tla::MakeShape(tla::Int<16>{}, CeilDiv(mPartActual, C0_NUM_PER_FRACTAL)),
                                   tla::MakeShape(tla::Int<16>{}, CeilDiv(nPartActual, C0_NUM_PER_FRACTAL))),
                    tla::MakeStride(tla::MakeStride(tla::Int<16>{}, tla::_256{}),
                                    tla::MakeStride(tla::Int<1>{},
                                                    CeilDiv(mPartActual, C0_NUM_PER_FRACTAL) * C0_NUM_PER_FRACTAL * C0_NUM_PER_FRACTAL)));
                auto l0C = qidL0C_.template AllocTensor<ElementAccumulator>();
                auto l0CTensor = tla::MakeTensor(l0C, l0CLayout, Arch::PositionL0C{});

                for (auto kOuterIndex = 0; kOuterIndex < kOuterIter; ++kOuterIndex) {
                    int l1K = (kOuterIndex + 1 == kOuterIter) ? tailL1K : L1_K;
                    // -----------------Step1: GM -> L1 -----------------
                    auto aTileHeight = TRANS_A ? l1K : mPartActual;
                    auto aTileWidth = TRANS_A ? mPartActual : l1K;
                    auto aL1Row = TRANS_A ? kOuterIndex : mIndex;
                    auto aL1Col = TRANS_A ? mIndex : kOuterIndex;

                    auto l1ALayout = tla::MakeLayout<ElementA, layout::zN>(aTileHeight, aTileWidth);
                    l1A_ = qidL1A_.template AllocTensor<ElementA>();
                    using CopyGmToA1 = typename TileCopy_::template CopyGmToA1<SrcATensor>;

                    auto L1ATensor = tla::MakeTensor(l1A_, l1ALayout, Arch::PositionL1{});
                    auto SrcATlaTensor = tla::MakeTensor(a.data(), a.layout(),
                                                         tla::MakeCoord(aL1Row * (TRANS_A ? L1_K : L0_M),
                                                                        aL1Col * (TRANS_A ? L0_M : L1_K)),
                                                         Arch::PositionGM{});
                    CopyGmToA1 copyGmToA1;
                    copyGmToA1(L1ATensor, SrcATlaTensor);
                    
                    qidL1A_.EnQue(l1A_);

                    auto bTileHeight = nPartActual;
                    auto bTileWidth = l1K;
                    auto bL1Row = nIndex;
                    auto bL1Col = kOuterIndex;
                    using CopyGmToB1 = typename TileCopy_::template CopyGmToB1<SrcBTensor>;
                    using CopyGmToB1Idx = typename TileCopy_::template CopyGmToB1Idx<SparseIdxTensor>;
                    CopyGmToB1 copyGmToB1;
                    CopyGmToB1Idx copyGmToB1Idx;

                    auto l1BLayout = tla::MakeLayout<ElementB, layout::zN>(bTileHeight, bTileWidth / DENSE_MATRIX_B_OFFSET);
                    l1B_ = qidL1B_.template AllocTensor<ElementB>();

                    auto L1BTensor = tla::MakeTensor(l1B_, l1BLayout, Arch::PositionL1{});
                    auto SrcBTlaTensor = tla::MakeTensor(b.data(), b.layout(),
                                                         tla::MakeCoord(bL1Row * L0_N, bL1Col * L1_K / DENSE_MATRIX_B_OFFSET),
                                                         Arch::PositionGM{});

                    auto l1BIndexLayout = 
                        tla::MakeLayout<int32_t, layout::zN>(bTileHeight, bTileWidth / INDEX_MATRIX_OFFSET);
                    l1BIdx_ = qidL1BIdx_.template AllocTensor<uint8_t>();

                    auto l1BIdxTensor = tla::MakeTensor(l1BIdx_, l1BIndexLayout, Arch::PositionL1{});
                    auto sparseIdxTlaTensor = tla::MakeTensor(sparseIdx.data(), sparseIdx.layout(),
                                                              tla::MakeCoord(bL1Row * L0_N, bL1Col * L1_K / INDEX_MATRIX_OFFSET),
                                                              Arch::PositionGM{});

                    copyGmToB1(L1BTensor, SrcBTlaTensor);

                    copyGmToB1Idx(l1BIdxTensor, sparseIdxTlaTensor);

                    qidL1B_.EnQue(l1B_);
                    qidL1BIdx_.EnQue(l1BIdx_);
                    qidL1A_.DeQue();
                    qidL1B_.DeQue();
                    qidL1BIdx_.DeQue();

                    int32_t kInnerIter =
                        (kOuterIndex + 1 == kOuterIter) ? CeilDiv(tailL1K, L0_K) : CeilDiv(L1_K, L0_K);
                    for (auto kInnerIndex = 0; kInnerIndex < kInnerIter; ++kInnerIndex) {
                        int baseK =
                            (kOuterIndex + 1 == kOuterIter) && (kInnerIndex + 1 == kInnerIter) ? tailBaseK : L0_K;

                        // -----------------Step2: L1 -> L0-----------------
                        auto& bufferPool = tbufPoolL0_.Allocate();

                        auto aBaseHeight = TRANS_A ? baseK : mPartActual;
                        auto aBaseWidth = TRANS_A ? mPartActual : baseK;
                        auto aL0Row = TRANS_A ? kInnerIndex : mIndex;
                        auto aL0Col = TRANS_A ? mIndex : kInnerIndex;
                        auto l0ALayout = tla::MakeLayout<ElementA, layout::zZ>(aBaseHeight, aBaseWidth);
                        l0A_ = bufferPool.template GetBuffer<AscendC::TPosition::A2, ElementA>();

                        auto l0ATensor = tla::MakeTensor(l0A_, l0ALayout, Arch::PositionL0A{});

                        auto l1ATensor = tla::MakeTensor(L1ATensor.data(), L1ATensor.layout(),
                                                         tla::MakeCoord(aL0Row * (TRANS_A ? L0_K : 0),
                                                                        aL0Col * (TRANS_A ? 0 : L0_K)),
                                                         Arch::PositionL1{});
                        copyA1ToA2_(l0ATensor, l1ATensor);


                        auto bBaseHeight = nPartActual;
                        auto bBaseWidth = baseK;
                        auto bL0Row = nIndex;
                        auto bL0Col = kInnerIndex;
                        auto l0BLayout = tla::MakeLayout<ElementB, layout::nZ>(
                                         bBaseHeight, bBaseWidth / DENSE_MATRIX_B_OFFSET);
                        l0B_ = bufferPool.template GetBuffer<AscendC::TPosition::B2, ElementB>();

                        auto l0BTensor = tla::MakeTensor(l0B_, l0BLayout, Arch::PositionL0B{});
                        auto l1BTensor = tla::MakeTensor(L1BTensor.data(), L1BTensor.layout(),
                                                         tla::MakeCoord(0, bL0Col * L0_K / DENSE_MATRIX_B_OFFSET),
                                                         Arch::PositionL1{});

                        copyB1ToB2_(l0BTensor, l1BTensor, l1BIdxTensor);

                        bufferPool.EnQue();
                        bufferPool.DeQue();

                        //  -----------------Step3: compute-----------------
                        AscendC::LocalTensor<ElementA> l0ALocal;
                        AscendC::LocalTensor<ElementB> l0BLocal;
                        l0ALocal.SetAddr(l0A_.address_);
                        l0BLocal.SetAddr(l0B_.address_);

                        AscendC::MmadParams mmadParams;
                        // GEMV is automatically enabled when setting M=1 in normal mode
                        mmadParams.m = (mPartActual == 1 ? ALIGN_NUM : mPartActual);
                        mmadParams.k = baseK;
                        mmadParams.n = nPartActual;
                        mmadParams.unitFlag = 0;
                        mmadParams.cmatrixInitVal = (kOuterIndex == 0) && (kInnerIndex == 0) ? true : false;
                        MmadWithSparse(l0C, l0ALocal, l0BLocal, mmadParams);
                        if ((mPartActual / ALIGN_NUM) * (nPartActual / ALIGN_NUM) < LIMIT_MNSIZE) {
                            AscendC::PipeBarrier<PIPE_M>();
                        }
                        bufferPool.Free();
                    }
                    qidL1A_.FreeTensor(l1A_);
                    qidL1B_.FreeTensor(l1B_);
                    qidL1BIdx_.FreeTensor(l1BIdx_);

                    qidL0C_.EnQue(l0C);
                    qidL0C_.template DeQue<ElementAccumulator>();
                }
                // -----------------Step4: L0C -> GM-----------------
                auto l0CSrcTensor = tla::MakeTensor(l0CTensor.data(), l0CTensor.layout(),
                                    tla::MakeCoord(mIndex * L0_M, nIndex * L0_N),
                                    Arch::PositionL0C{});
                copyCo1ToGm(c, l0CSrcTensor);

                qidL0C_.FreeTensor(l0C);
            }
        }
    }

private:
/**
     * @brief Calculate the used size of L1 cache
     * @param [in] dbL1Flag: flag indicating whether L1 ping pong double buffer is enabled
     * @return The size of L1 cache that has been used
     */
    CATLASS_DEVICE
    constexpr int32_t GetL1UsedSize(int32_t dbL1Flag)
    {
        int32_t sharedl1Size = 0;
        if constexpr (L1ATlaTensor::position != AscendC::TPosition::A1) {
            // L1 DB ON
            sharedl1Size +=
                dbL1Flag * L0_M * L1_K * sizeof(ElementA);
        }
        if constexpr (L1BTlaTensor::position != AscendC::TPosition::A1) {
            // L1 DB ON
            sharedl1Size += dbL1Flag * L0_N * (L1_K / DENSE_MATRIX_B_OFFSET + L1_K / INDEX_MATRIX_OFFSET) *
                            sizeof(ElementB);
        }
        return sharedl1Size;
    }

    /**
     * @brief End function, release all events
     */
    CATLASS_DEVICE
    void End()
    {
        qidL1A_.FreeAllEvent();
        qidL1B_.FreeAllEvent();
        qidL1BIdx_.FreeAllEvent();
        qidL0C_.FreeAllEvent();
        event_t eventIDFixToM = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::FIX_M));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(eventIDFixToM);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(eventIDFixToM);
    }

private:
    CopyA1ToA2 copyA1ToA2_;
    CopyB1ToB2 copyB1ToB2_;

    AscendC::TQueBind<AscendC::TPosition::GM, AscendC::TPosition::A1, 1, 1>
        qidL1A_;
    AscendC::TQueBind<AscendC::TPosition::GM, AscendC::TPosition::A1, 1, 1>
        qidL1B_;
    AscendC::TQueBind<AscendC::TPosition::GM, AscendC::TPosition::A1, 1, 0>
        qidL1BIdx_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> qidL0C_;
    Tile::TBufPoolL0 tbufPoolL0_;
    AscendC::LocalTensor<ElementA> l1A_;
    AscendC::LocalTensor<ElementB> l1B_;
    AscendC::LocalTensor<ElementA> l0A_;
    AscendC::LocalTensor<ElementB> l0B_;
    AscendC::LocalTensor<ElementSparseIndex> l1BIdx_;
};
} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_MMAD_SPARSE_TLA_HPP