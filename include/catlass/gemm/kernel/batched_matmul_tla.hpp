/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_KERNEL_BATCHED_MATMUL_TLA_HPP
#define CATLASS_GEMM_KERNEL_BATCHED_MATMUL_TLA_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Kernel {

/// Batched Matmul kernel (TLA) that intentionally uses underscore slicing:
/// - Build a 3D GM tensor: (batch, M, K)/(batch, K, N)/(batch, M, N)
/// - Slice per batch: tensorA3(b, _, _) -> rank-2 subtensor view
/// - Run the regular block scheduler / BlockMmad on the subtensor
template <class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class BatchedMatmulTla {
public:
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;

    using ElementA = typename BlockMmad::ElementA;
    using LayoutA  = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB  = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC  = typename BlockMmad::LayoutC;

    using BlockScheduler = BlockScheduler_;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});

    struct Params {
        uint32_t batchCount;
        GemmCoord problemShape;
        GM_ADDR ptrA;
        LayoutA layoutA;
        GM_ADDR ptrB;
        LayoutB layoutB;
        GM_ADDR ptrC;
        LayoutC layoutC;

        CATLASS_HOST_DEVICE Params() : batchCount(1) {}

        CATLASS_HOST_DEVICE
        Params(uint32_t batchCount_,
               GemmCoord const& problemShape_,
               GM_ADDR ptrA_, LayoutA layoutA_,
               GM_ADDR ptrB_, LayoutB layoutB_,
               GM_ADDR ptrC_, LayoutC layoutC_)
            : batchCount(batchCount_),
              problemShape(problemShape_),
              ptrA(ptrA_), layoutA(layoutA_),
              ptrB(ptrB_), layoutB(layoutB_),
              ptrC(ptrC_), layoutC(layoutC_) {}
    };

    struct Arguments {
        uint32_t batchCount;
        GemmCoord problemShape;
        uint8_t* ptrA; LayoutA layoutA;
        uint8_t* ptrB; LayoutB layoutB;
        uint8_t* ptrC; LayoutC layoutC;
    };

    static bool CanImplement(Arguments const&) { return true; }
    static size_t GetWorkspaceSize(Arguments const&) { return 0; }

    static Params ToUnderlyingArguments(Arguments const& args, uint8_t*) {
        return Params{args.batchCount, args.problemShape, args.ptrA, args.layoutA, args.ptrB, args.layoutB, args.ptrC, args.layoutC};
    }

    CATLASS_DEVICE BatchedMatmulTla() {}

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params) {
        BlockScheduler matmulBlockScheduler(params.problemShape, MakeCoord(L1_TILE_M, L1_TILE_N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        Arch::Resource<ArchTag> resource;
        BlockMmad blockMmad(resource);

        // GM tensors (flattened: batch-major contiguous)
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer((__gm__ ElementA*)params.ptrA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer((__gm__ ElementB*)params.ptrB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer((__gm__ ElementC*)params.ptrC);

        uint32_t batchCount = params.batchCount;
        uint32_t m = params.problemShape.m();
        uint32_t n = params.problemShape.n();
        uint32_t k = params.problemShape.k();

        // 3D layouts (batch, rows, cols)
        auto layoutA3 = tla::MakeLayout(
            tla::MakeShape(batchCount, m, k),
            tla::MakeStride((int64_t)m * (int64_t)k, (int64_t)k, tla::Int<1>{}),
            tla::MakeShape(batchCount, m, k));
        auto layoutB3 = tla::MakeLayout(
            tla::MakeShape(batchCount, k, n),
            tla::MakeStride((int64_t)k * (int64_t)n, (int64_t)n, tla::Int<1>{}),
            tla::MakeShape(batchCount, k, n));
        auto layoutC3 = tla::MakeLayout(
            tla::MakeShape(batchCount, m, n),
            tla::MakeStride((int64_t)m * (int64_t)n, (int64_t)n, tla::Int<1>{}),
            tla::MakeShape(batchCount, m, n));

        auto tensorA3 = tla::MakeTensor(gmA, layoutA3, Arch::PositionGM{});
        auto tensorB3 = tla::MakeTensor(gmB, layoutB3, Arch::PositionGM{});
        auto tensorC3 = tla::MakeTensor(gmC, layoutC3, Arch::PositionGM{});

        for (uint32_t b = 0; b < batchCount; ++b) {
            // Real underscore slicing usage: 3D -> 2D subtensor per batch.
            auto tensorA = tensorA3(b, tla::_, tla::_);
            auto tensorB = tensorB3(b, tla::_, tla::_);
            auto tensorC = tensorC3(b, tla::_, tla::_);

            for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
                GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);

                auto tensorBlockA = tla::local_tile(
                    tensorA, tla::MakeCoord(blockCoord.m(), 0), tla::MakeShape(L1_TILE_M, k));
                auto tensorBlockB = tla::local_tile(
                    tensorB, tla::MakeCoord(0, blockCoord.n()), tla::MakeShape(k, L1_TILE_N));
                auto tensorBlockC = tla::local_tile(
                    tensorC, tla::MakeCoord(blockCoord.m(), blockCoord.n()), tla::MakeShape(L1_TILE_M, L1_TILE_N));

                blockMmad(tensorBlockA, tensorBlockB, tensorBlockC);
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const&) {}
};

} // namespace Catlass::Gemm::Kernel

#endif // CATLASS_GEMM_KERNEL_BATCHED_MATMUL_TLA_HPP

