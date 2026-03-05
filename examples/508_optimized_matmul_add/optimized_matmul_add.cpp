/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// By setting the K_MAX_SHAPE_DIM macro, the dimension of the AscendC Tensor's ShapeInfo is configured to 0,
// optimizing stack space. If you need to use the ShapeInfo of the AscendC Tensor, please undefine this macro.
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/epilogue/tile/tile_elemwise_add.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/optimized_matmul_epilogue.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"

#include "golden.hpp"
#include "helper.hpp"

using namespace Catlass;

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
struct TileCopyOpt : public Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, BiasType> {
    using Base = Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, BiasType>;
    using ElementA = typename Base::ElementA;
    using ElementB = typename Base::ElementB;
    using ElementAccumulator = typename Base::ElementAccumulator;

    // When matrix A is row-major, if the number of rows in matrix A is less than 16,
    // using the CopyGmToL1IntervalDataCopy method can improve the transfer efficiency.
    // The situation is similar for matrix B. If the above conditions are met,
    // please uncomment the following and comment out the original matrix A transfer method

    // using CopyGmToL1A = Gemm::Tile::CopyGmToL1IntervalDataCopy<ArchTag, AType>;

    using CopyGmToL1A = typename Base::CopyGmToL1A;
    using CopyGmToL1B = typename Base::CopyGmToL1B;

    using CopyL1ToL0A = typename Base::CopyL1ToL0A;
    using CopyL1ToL0B = typename Base::CopyL1ToL0B;

    using CopyL0CToGm = typename Base::CopyL0CToGm;
    using BiasTypeSelector = typename Base::BiasTypeSelector;
    using CopyGmToL1Bias = typename Base::CopyGmToL1Bias;
    using CopyL1ToBT = typename Base::CopyL1ToBT;
};

constexpr uint32_t alignByByte = 512;
constexpr uint32_t alignByElement = alignByByte / sizeof(bfloat16);

using ArchTag = Arch::AtlasA2;
constexpr bool ENABLE_UNIT_FLAG = true;
constexpr bool ENABLE_SHUFFLE_K = true;
using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementC = float;
using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;

using AType = Gemm::GemmType<ElementA, LayoutA>;
using BType = Gemm::GemmType<ElementB, LayoutB>;
using CType = Gemm::GemmType<ElementC, LayoutC>;

//using DispatchPolicy = Gemm::MmadAtlasA2Preload<ENABLE_UNIT_FLAG, ENABLE_SHUFFLE_K>;
using ArchTag = Arch::AtlasA2;
constexpr uint32_t preloadStages = 1;
constexpr uint32_t l1Stages = 2;
constexpr uint32_t l0AStages = 2;
constexpr uint32_t l0BStages = 2;
constexpr uint32_t l0CStages = 1;
constexpr uint32_t workspaceStages = 2;
// Block level, define BlockMmad
constexpr bool enableUnitFlag = true;
constexpr bool enableShuffleK = true;
using DispatchPolicy = Gemm::MmadAtlasA2PreloadAsyncWithCallback<
    preloadStages,
    l1Stages, l0AStages, l0BStages, l0CStages,
    enableUnitFlag, enableShuffleK
>;

// if LayoutA and LayoutB is both ColumnMajor,
// L1TileShape using GemmShape<256, 128, 256> can achieve better performance.
using L1TileShape = std::conditional_t<
    std::is_same_v<LayoutA, layout::ColumnMajor> && std::is_same_v<LayoutB, layout::ColumnMajor>,
    GemmShape<256, 128, 256>,
    GemmShape<128, 256, 256>>;
using L0TileShape = std::conditional_t<
    std::is_same_v<LayoutA, layout::ColumnMajor> && std::is_same_v<LayoutB, layout::ColumnMajor>,
    GemmShape<256, 128, 64>,
    GemmShape<128, 256, 64>>;
using BlockScheduler30 = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
using BlockScheduler31 = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

using Options = GemmOptions;

static void Run(const Options &options) {
    aclrtStream stream{nullptr};

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(options.deviceId));
    ACL_CHECK(aclrtCreateStream(&stream));

    uint32_t m = options.problemShape.m();
    uint32_t n = options.problemShape.n();
    uint32_t k = options.problemShape.k();

    LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(m, k);
    LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(k, n);
    LayoutC layoutC = LayoutC::template MakeLayout<ElementC>(m, n);
    LayoutC layoutD = LayoutC::template MakeLayout<ElementC>(m, n);
    size_t lenA = layoutA.Capacity();
    size_t lenB = layoutB.Capacity();
    size_t lenC = layoutC.Capacity();
    size_t lenD = lenC;
    size_t lenX = lenD;

    size_t sizeA = lenA * sizeof(bfloat16);
    size_t sizeB = lenB * sizeof(bfloat16);
    size_t sizeC = lenC * sizeof(float);
    size_t sizeD = lenD * sizeof(float);

    bool isNeedPaddingA = IsNeedPadding(layoutA, alignByElement);
    bool isNeedPaddingB = IsNeedPadding(layoutB, alignByElement);

    // PaddingTag can be NO_PADDING, PADDING_BLOCK_ND, or PADDING_ND.
    using PaddingTag = Catlass::Gemm::Kernel::PaddingTag;
    // Layout zN or layout nZ does not require padding operation for PADDING_NZ.
    // Changing PADDING_NZ to PADDING_BLOCK_ND is another option worth trying.
    // If using PADDING_BLOCK_ND, COMPUTE_LENGTH_A/COMPUTE_LENGTH_B should change 48KB to 96KB which is used in UB.
    constexpr PaddingTag paddingTagA = (std::is_same_v<LayoutA, layout::zN> || std::is_same_v<LayoutA, layout::nZ>)
                                           ? PaddingTag::NO_PADDING
                                           : PaddingTag::PADDING_NZ;
    constexpr PaddingTag paddingTagB = (std::is_same_v<LayoutB, layout::zN> || std::is_same_v<LayoutB, layout::nZ>)
                                           ? PaddingTag::NO_PADDING
                                           : PaddingTag::PADDING_NZ;
    static const uint32_t COMPUTE_LENGTH_A = 48 * 1024 / sizeof(ElementA);
    using PaddingBuilderA = Catlass::Gemm::Kernel::PaddingBuilder<
        ArchTag, ElementA, LayoutA, COMPUTE_LENGTH_A, paddingTagA>;
    using GlobalPaddingA = typename PaddingBuilderA::Padding;
    static const uint32_t COMPUTE_LENGTH_B = 48 * 1024 / sizeof(ElementB);
    using PaddingBuilderB = Catlass::Gemm::Kernel::PaddingBuilder<
        ArchTag, ElementB, LayoutB, COMPUTE_LENGTH_B, paddingTagB>;
    using GlobalPaddingB = typename PaddingBuilderB::Padding;

    std::vector<bfloat16> hostA(lenA);
    std::vector<bfloat16> hostB(lenB);
    std::vector<float> hostX(lenX);
    golden::FillRandomData<bfloat16>(hostA, -5.0f, 5.0f);
    golden::FillRandomData<bfloat16>(hostB, -5.0f, 5.0f);
    golden::FillRandomData<float>(hostX, -5.0f, 5.0f);

    uint8_t *deviceA{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *deviceB{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));

    uint8_t *deviceD{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(&deviceD), sizeD, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceD, sizeD, hostX.data(), sizeD, ACL_MEMCPY_HOST_TO_DEVICE));

    // Prepare FFTS address
    uint32_t fftsLen{0};
    uint64_t fftsAddr{0};
    RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

    // Get the number of cube cores of the current hardware
    auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();

    // Block level, define BlockEpilogue
    using EpilogueDispatchPolicy = Epilogue::EpilogueAtlasA2ElemWiseOneSource;
    using XType = Gemm::GemmType<float, LayoutC>;
    using DType = Gemm::GemmType<float, LayoutC>;
    using ComputeType = XType;
    constexpr uint32_t computeLength = 16384;
    using TileElemWiseEpilogue = Epilogue::Tile::TileElemWiseAdd<ArchTag, ComputeType, computeLength>;
    using EpilogueTileCopy = Epilogue::Tile::TileCopy<ArchTag, CType, XType, DType>;
    using BlockEpilogue = Epilogue::Block::BlockEpilogue<EpilogueDispatchPolicy, CType, XType, DType,
        TileElemWiseEpilogue, EpilogueTileCopy>;
    std::vector<float> hostD(lenD);
    if (m > n) {
        if (isNeedPaddingA && isNeedPaddingB) {
            using LayoutMmadA = typename PaddingBuilderA::LayoutAfterPadding;
            using LayoutMmadB = typename PaddingBuilderB::LayoutAfterPadding;
            using ATypeMmad = Gemm::GemmType<ElementA, LayoutMmadA>;
            using BTypeMmad = Gemm::GemmType<ElementB, LayoutMmadB>;
            using TileCopy = TileCopyOpt<ArchTag, ATypeMmad, BTypeMmad, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, ATypeMmad, BTypeMmad, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                GlobalPaddingA, GlobalPaddingB, BlockMmadOpt, BlockEpilogue, BlockScheduler30, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else if (isNeedPaddingA) {
            using LayoutMmadA = typename PaddingBuilderA::LayoutAfterPadding;
            using ATypeMmad = Gemm::GemmType<ElementA, LayoutMmadA>;
            using TileCopy = TileCopyOpt<ArchTag, ATypeMmad, BType, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, ATypeMmad, BType, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                GlobalPaddingA, void, BlockMmadOpt, BlockEpilogue, BlockScheduler30, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else if (isNeedPaddingB) {
            using LayoutMmadB = typename PaddingBuilderB::LayoutAfterPadding;
            using BTypeMmad = Gemm::GemmType<ElementB, LayoutMmadB>;
            using TileCopy = TileCopyOpt<ArchTag, AType, BTypeMmad, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, AType, BTypeMmad, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                void, GlobalPaddingB, BlockMmadOpt, BlockEpilogue, BlockScheduler30, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else {
            using TileCopy = TileCopyOpt<ArchTag, AType, BType, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                void, void, BlockMmadOpt, BlockEpilogue, BlockScheduler30, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        }
    } else {
        if (isNeedPaddingA && isNeedPaddingB) {
            using LayoutMmadA = typename PaddingBuilderA::LayoutAfterPadding;
            using LayoutMmadB = typename PaddingBuilderB::LayoutAfterPadding;
            using ATypeMmad = Gemm::GemmType<ElementA, LayoutMmadA>;
            using BTypeMmad = Gemm::GemmType<ElementB, LayoutMmadB>;
            using TileCopy = TileCopyOpt<ArchTag, ATypeMmad, BTypeMmad, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, ATypeMmad, BTypeMmad, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                GlobalPaddingA, GlobalPaddingB, BlockMmadOpt, BlockEpilogue, BlockScheduler31, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else if (isNeedPaddingA) {
            using LayoutMmadA = typename PaddingBuilderA::LayoutAfterPadding;
            using ATypeMmad = Gemm::GemmType<ElementA, LayoutMmadA>;
            using TileCopy = TileCopyOpt<ArchTag, ATypeMmad, BType, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, ATypeMmad, BType, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                GlobalPaddingA, void, BlockMmadOpt, BlockEpilogue, BlockScheduler31, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else if (isNeedPaddingB) {
            using LayoutMmadB = typename PaddingBuilderB::LayoutAfterPadding;
            using BTypeMmad = Gemm::GemmType<ElementB, LayoutMmadB>;
            using TileCopy = TileCopyOpt<ArchTag, AType, BTypeMmad, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, AType, BTypeMmad, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                void, GlobalPaddingB, BlockMmadOpt, BlockEpilogue, BlockScheduler31, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        } else {
            using TileCopy = TileCopyOpt<ArchTag, AType, BType, CType>;
            using BlockMmadOpt = Gemm::Block::BlockMmad<
                DispatchPolicy, L1TileShape, L0TileShape, AType, BType, CType, void, TileCopy>;
            using MatmulKernel = Gemm::Kernel::OptimizedMatmulEpilogue<
                void, void, BlockMmadOpt, BlockEpilogue, BlockScheduler31, workspaceStages>;
            MatmulKernel::Arguments arguments{options.problemShape, sizeof(ElementC), deviceA, deviceB, deviceD, aicCoreNum};
            using MatmulAdapter = Gemm::Device::DeviceGemm<MatmulKernel>;
            MatmulAdapter matmul_op;
            RunAdapter(matmul_op, arguments, stream, aicCoreNum, fftsAddr);
        }
    }

    ACL_CHECK(aclrtMemcpy(hostD.data(), sizeD, deviceD, sizeD, ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> hostGolden(lenD);
    golden::ComputeMatmulElemWiseAdd(options.problemShape, hostA, layoutA, hostB, layoutB, hostX, hostGolden, layoutD);

    std::vector<uint64_t> errorIndices = golden::CompareData(hostD, hostGolden, k);
    if (errorIndices.empty()) {
        std::cout << "Compare success." << std::endl;
    } else {
        std::cerr << "Compare failed. Error count: " << errorIndices.size() << std::endl;
    }

    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceD));
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(options.deviceId));
    ACL_CHECK(aclFinalize());
}

int main(int argc, const char **argv) {
    Options options;
    if (options.Parse(argc, argv) != 0) {
        return -1;
    }
    Run(options);
    return 0;
}