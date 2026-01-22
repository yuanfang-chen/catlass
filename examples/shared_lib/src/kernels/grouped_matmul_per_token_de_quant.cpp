/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <acl/acl.h>
#include "catlass_kernel.h"
#include "common.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_broadcast_mul.hpp"
#include "catlass/epilogue/tile/tile_broadcast_one_blk.hpp"
#include "catlass/epilogue/tile/tile_swizzle.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/kernel/grouped_matmul_slice_m_per_token_dequant_multistage_workspace.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"


namespace Catlass {
template <
    /// Tag indicating architecture
    class ArchTag,
    /// GemmType for A matrix operand
    class AType,
    /// GemmType type for B matrix operand
    class BType,
    /// GemmType type for C matrix operand
    class CType,
    /// GemmType type for Bias operand
    class BiasType = void>
struct TileCopyGMMPTD : public Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, BiasType> {
    using Base = Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, BiasType>;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    using ElementAccumulator = typename Base::ElementAccumulator;

    using CopyGmToL1A = Gemm::Tile::CopyGmToL1GMMPTD<ArchTag, AType>;
    using CopyGmToL1B = typename Base::CopyGmToL1B;

    using CopyL1ToL0A = typename Base::CopyL1ToL0A;
    using CopyL1ToL0B = typename Base::CopyL1ToL0B;

    using CopyL0CToGm = typename Base::CopyL0CToGm;
    using BiasTypeSelector = typename Base::BiasTypeSelector;
    using CopyGmToL1Bias = typename Base::CopyGmToL1Bias;
    using CopyL1ToBT = typename Base::CopyL1ToBT;
};
} // namespace Catlass

namespace CatlassKernel {
using namespace Catlass;
template <class LayoutA,
          class LayoutB,
          class LayoutC,
          class InDType,
          class OutDType,
          KernelInfo::GMMSplit GMM_SPLIT,
          bool K_GT_N>
void GMMSliceMPerTokenDeQuantImpl(const uint32_t blockNum, aclrtStream stream, const KernelInfo &kernelInfo) {
    GemmCoord problemShape{kernelInfo.m, kernelInfo.n, kernelInfo.k};
    uint32_t problemCount = kernelInfo.g;
    uint8_t *deviceA = kernelInfo.inputAddr.at(0);
    uint8_t *deviceB = kernelInfo.inputAddr.at(1);
    uint8_t *deviceGroupList = kernelInfo.inputAddr.at(2);
    uint8_t *deviceScale = kernelInfo.inputAddr.at(3);
    uint8_t *devicePerTokenScale = kernelInfo.inputAddr.at(4);
    uint8_t *deviceC = kernelInfo.outputAddr.at(0);
    constexpr bool SPLITK_OR_SPLITM_K_GT_N = GMM_SPLIT == KernelInfo::GMMSplit::SPLIT_K || !K_GT_N;

    // Prepare FFTS address
    uint32_t fftsLen{0};
    uint64_t fftsAddr{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    using ArchTag = Arch::AtlasA2;
    constexpr uint32_t preloadStages = 1;
    constexpr uint32_t l1Stages = 2;
    constexpr uint32_t l0AStages = 2;
    constexpr uint32_t l0BStages = 2;
    constexpr uint32_t l0CStages = 1;
    constexpr uint32_t workspaceStages = 2;
    constexpr bool enableUnitFlag = false;
    constexpr bool enableShuffleK = true;

    using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncWithCallback<
        preloadStages, l1Stages, l0AStages, l0BStages, l0CStages, enableUnitFlag, enableShuffleK>;
    using L1TileShape = GemmShape<128, 256, 512>;
    using L0TileShape = GemmShape<128, 256, 128>;

    using AType = Gemm::GemmType<InDType, LayoutA>;
    using BType = Gemm::GemmType<InDType, LayoutB>;
    using CType = Gemm::GemmType<int32_t, LayoutC>;

    using TileCopyMmad = TileCopyGMMPTD<ArchTag, AType, BType, CType>;
    using BlockMmad =
        Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopyMmad>;

    constexpr uint32_t ubStages = 2;
    using EpilogueDispatchPolicy = Epilogue::EpilogueAtlasA2PerTokenDequant<ubStages>;
    using ScaleType = Gemm::GemmType<OutDType, layout::VectorLayout>;
    using PerTokenScaleType = Gemm::GemmType<OutDType, layout::VectorLayout>;
    using DType = Gemm::GemmType<OutDType, layout::RowMajor>;

    using RowBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;
    using BroadcastOneBlkType = Gemm::GemmType<float, layout::RowMajor>;
    using OneBlkColumnBroadcastMulType = Gemm::GemmType<float, layout::RowMajor>;

    using EpilogueTileShape = MatrixShape<32, 256>;
    using TileRowBroadcastMul = Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
    using TileBroadcastOneBlk =
        Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
    using TileOneBlkColumnBroadcastMul =
        Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
    using TileCopy = Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, DType>;
    using TileScheduler = Epilogue::Tile::EpilogueHorizontalTileSwizzle;

    using BlockEpilogue = Epilogue::Block::BlockEpilogue<
        EpilogueDispatchPolicy, CType, ScaleType, PerTokenScaleType, DType, TileRowBroadcastMul, TileBroadcastOneBlk,
        TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;

    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    // kernel level
    using MatmulKernel = typename Gemm::Kernel::GroupedMatmulSliceMPerTokenDequantMultiStageWorkspace<
        BlockMmad, BlockEpilogue, BlockScheduler, workspaceStages, ElementGroupList>;

    using MatmulAdapter = typename Gemm::Device::DeviceGemm<MatmulKernel>;

    typename MatmulKernel::Arguments arguments{
        problemShape, problemCount, blockNum, deviceGroupList, deviceA, deviceB,
        deviceScale, devicePerTokenScale, deviceC};

    MatmulAdapter matmulOp;
    RunAdapter<MatmulAdapter>(matmulOp, arguments, stream, blockNum, fftsAddr);
}

void GMMSliceMPerTokenDeQuant(const uint32_t blockNum, aclrtStream stream, const KernelInfo &kernelInfo) {
    if (kernelInfo.split == KernelInfo::GMMSplit::SPLIT_M) {
        if (kernelInfo.k > kernelInfo.n) {
            if (kernelInfo.inputDataType == ACL_INT8 && kernelInfo.outputDataType == ACL_BF16) {
                GMMSliceMPerTokenDeQuantImpl<layout::RowMajor, layout::RowMajor, layout::RowMajor, int8_t, bfloat16_t,
                                  KernelInfo::GMMSplit::SPLIT_M, true>(blockNum, stream, kernelInfo);
            }
        } else {
            if (kernelInfo.inputDataType == ACL_INT8 && kernelInfo.outputDataType == ACL_BF16) {
                GMMSliceMPerTokenDeQuantImpl<layout::RowMajor, layout::RowMajor, layout::RowMajor, int8_t, bfloat16_t,
                                  KernelInfo::GMMSplit::SPLIT_M, false>(blockNum, stream, kernelInfo);
            }
        }
    }
}
} // namespace CatlassKernel