/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/device/device_gemm.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/status.hpp"
#include "mla_preprocess_tiling.cpp"
using namespace Catlass;

namespace {
    static constexpr uint32_t HE = 7168;
    static constexpr uint32_t QK_DIM = 128;
    static constexpr uint32_t QK_ROPE_DIM = 64;
    static constexpr uint32_t QK_D_DR = QK_DIM + QK_ROPE_DIM;
    static constexpr uint32_t HCQ = 1536;
    static constexpr uint32_t HCKV = 512;
    static constexpr uint32_t HCKV_DR_HCQ = HCKV + QK_ROPE_DIM + HCQ;

    CATLASS_HOST_DEVICE  
    static int64_t get_s1_workspace_size(uint32_t bs, uint32_t he) {
        return (uint64_t)RoundUp<512>(bs * he * sizeof(int8_t));
    }

    CATLASS_HOST_DEVICE  
    static int64_t get_s2_workspace_size(uint32_t bs, uint32_t headNum) {
        return (uint64_t)RoundUp<512>(bs * max(HCKV_DR_HCQ, headNum * QK_D_DR) * sizeof(int32_t));
    }

    CATLASS_HOST_DEVICE
    static int64_t get_s3_workspace_size(uint32_t bs) {
        return (uint64_t)RoundUp<512>(bs * HCKV_DR_HCQ * sizeof(half));
    }

    CATLASS_HOST_DEVICE
    static int64_t get_s4_workspace_size(uint32_t bs, uint32_t headNum) {
        return (int64_t)RoundUp<512>(bs * headNum * QK_D_DR * sizeof(half));
    }

    CATLASS_HOST_DEVICE
    static int64_t get_s5_workspace_size(uint32_t bs) {
        return (int64_t)RoundUp<512>(2 * bs * sizeof(float));
    }
}

CATLASS_HOST_DEVICE
size_t GetMlaPreprocessWorkspaceSize(uint32_t bs, uint32_t he, uint32_t headNum)
{
    uint32_t s1Size = get_s1_workspace_size(bs, he); //bs * he * sizeof(int8_t); // for ckv dr cq
    uint32_t s2Size = get_s2_workspace_size(bs, headNum); // bs * max(HCKV_DR_HCQ, headNum * QK_ROPE_DIM) * sizeof(int32_t);
    uint32_t s3Size = get_s3_workspace_size(bs); // bs * HCKV_DR_HCQ * sizeof(half);
    uint32_t s4Size = get_s4_workspace_size(bs, headNum); // bs * headNum * QK_ROPE_DIM * sizeof(half);
    uint32_t s5Size = get_s5_workspace_size(bs); // 2 * bs * sizeof(float);
    return s1Size + s2Size + s3Size + s4Size + s5Size;
}

struct MlaPreprocessKernelParams {
    GM_ADDR token_x;
    GM_ADDR weight_dkv_kr_dq;
    GM_ADDR weight_uq_qr;
    GM_ADDR weight_uk;
    GM_ADDR rmsNormGammaCq;
    GM_ADDR rmsNormGammaCkv;
    GM_ADDR rope_sin;
    GM_ADDR rope_cos;
    GM_ADDR cache_index;
    GM_ADDR kv_cache;
    GM_ADDR kr_cache;
    GM_ADDR dequant_scale_x;
    GM_ADDR dequant_scale_w_dkv_kr_dq;
    GM_ADDR dequant_scale_w_uq_qr;
    GM_ADDR quant_scale_ckv;
    GM_ADDR quant_scale_ckr;
    GM_ADDR query_out;
    GM_ADDR query_rope_out;
    GM_ADDR dequant_scale_q_nope;
    GM_ADDR workspace;
    MlaPreprocessTilingData mpTilingData;
    // Methods
    CATLASS_DEVICE
    MlaPreprocessKernelParams() {
    }
    CATLASS_DEVICE
    MlaPreprocessKernelParams(GM_ADDR token_x_,
                    GM_ADDR weight_dkv_kr_dq_,
                    GM_ADDR weight_uq_qr_,
                    GM_ADDR weight_uk_,
                    GM_ADDR rmsNormGammaCq_,
                    GM_ADDR rmsNormGammaCkv_,
                    GM_ADDR rope_sin_,
                    GM_ADDR rope_cos_,
                    GM_ADDR cache_index_,
                    GM_ADDR kv_cache_,
                    GM_ADDR kr_cache_,
                    GM_ADDR dequant_scale_x_,
                    GM_ADDR dequant_scale_w_dkv_kr_dq_,
                    GM_ADDR dequant_scale_w_uq_qr_,
                    GM_ADDR quant_scale_ckv_,
                    GM_ADDR quant_scale_ckr_,
                    GM_ADDR query_out_,
                    GM_ADDR query_rope_out_,
                    GM_ADDR dequant_scale_q_nope_,
                    GM_ADDR workspace_,
                    MlaPreprocessTilingData mpTilingData_)
        : token_x(token_x_)
        , weight_dkv_kr_dq(weight_dkv_kr_dq_)
        , weight_uq_qr(weight_uq_qr_)
        , weight_uk(weight_uk_)
        , rmsNormGammaCq(rmsNormGammaCq_)
        , rmsNormGammaCkv(rmsNormGammaCkv_)
        , rope_sin(rope_sin_)
        , rope_cos(rope_cos_)
        , cache_index(cache_index_)
        , kv_cache(kv_cache_)
        , kr_cache(kr_cache_)
        , dequant_scale_x(dequant_scale_x_)
        , dequant_scale_w_dkv_kr_dq(dequant_scale_w_dkv_kr_dq_)
        , dequant_scale_w_uq_qr(dequant_scale_w_uq_qr_)
        , quant_scale_ckv(quant_scale_ckv_)
        , quant_scale_ckr(quant_scale_ckr_)
        , query_out(query_out_)
        , query_rope_out(query_rope_out_)
        , dequant_scale_q_nope(dequant_scale_q_nope_)
        , workspace(workspace_)
        , mpTilingData(mpTilingData_) {
    }
};

template <class Quant, class RmsNormQuant, class RmsNormRopek, class Dequant, class Ropeq, 
          class MmadDkvKrDq, class MmadUqQr, class MmadEinSum, class BlockScheduler>
class MlaPreprocessKernel {
  public:
    using ArchTag = typename Quant::ArchTag;
    using T = typename Quant::T;
    using L1TileShape1 = typename MmadDkvKrDq::L1TileShape;
    using L1TileShape2 = typename MmadUqQr::L1TileShape;
    using L1TileShape3 = typename MmadEinSum::L1TileShape;
    using LayoutA1 = typename MmadDkvKrDq::LayoutA;
    using LayoutB1 = typename MmadDkvKrDq::LayoutB;
    using LayoutC1 = typename MmadDkvKrDq::LayoutC;
    using LayoutA2 = typename MmadUqQr::LayoutA;
    using LayoutB2 = typename MmadUqQr::LayoutB;
    using LayoutC2 = typename MmadUqQr::LayoutC;
    using LayoutA3 = typename MmadEinSum::LayoutA;
    using LayoutB3 = typename MmadEinSum::LayoutB;
    using LayoutC3 = typename MmadEinSum::LayoutC;

    static constexpr int32_t FLAG_ID_QUANT = 1;
    static constexpr int32_t FLAG_ID_MM_DKV_KR_DQ = 2;
    static constexpr int32_t FLAG_ID_EIN_SUM = 3;
    static constexpr int32_t FLAG_ID_RMSNORMQUANT = 4;
    static constexpr int32_t FLAG_ID_MM_UQ_QR = 6;
    static constexpr int32_t FLAG_ID_MMAIC = 7;
    static constexpr int32_t FLAG_ID_MMAIV = 8;
    static constexpr int32_t FLAG_ID_DEQUANT = 9;

    static constexpr uint32_t AXES_ALIGN_SIZE = 512;
    static constexpr uint32_t INTER_AICORE = 0;
    static constexpr uint32_t INNER_AICORE_AIV = 1;
    static constexpr uint32_t INNER_AICORE_AIC_AIV = 2;

    // Methods
    CATLASS_DEVICE
    MlaPreprocessKernel() {
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(MlaPreprocessKernelParams const &params);

    CATLASS_DEVICE
    void MatmulDkvKrDq(uint32_t bs, uint32_t he) {
        Catlass::GemmCoord problemShape{bs, HCKV_DR_HCQ, he};
        BlockScheduler matmulBlockScheduler(problemShape, MakeCoord(L1TileShape1::M, L1TileShape1::N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();

        MmadDkvKrDq mmadDkvKrDq(resource);
        LayoutA1 layoutA{bs, he};
        LayoutB1 layoutB = LayoutB1::template MakeLayout<int8_t>(he, HCKV_DR_HCQ);
        LayoutC1 layoutC{bs, HCKV_DR_HCQ};
        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            MatrixCoord offsetA{blockCoord.m() * L1TileShape1::M, blockCoord.k() * L1TileShape1::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape1::K, blockCoord.n() * L1TileShape1::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape1::M, blockCoord.n() * L1TileShape1::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);

            bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
            bool hasNextBlock = false;
            GemmCoord nextBlockIdCoord;
            GemmCoord nextActualBlockShape;
            if (loopIdx + AscendC::GetBlockNum() < coreLoops) {
                hasNextBlock = true;
                nextBlockIdCoord = matmulBlockScheduler.GetBlockCoord(loopIdx + AscendC::GetBlockNum());
                nextActualBlockShape = matmulBlockScheduler.GetActualBlockShape(nextBlockIdCoord);
            }
            MatrixCoord offsetNextA{nextBlockIdCoord.m() * L1TileShape1::M, nextBlockIdCoord.k() * L1TileShape1::K};
            MatrixCoord offsetNextB{nextBlockIdCoord.k() * L1TileShape1::K, nextBlockIdCoord.n() * L1TileShape1::N};
            int64_t gmOffsetNextA = layoutA.GetOffset(offsetNextA);
            int64_t gmOffsetNextB = layoutB.GetOffset(offsetNextB);

            MmDkvKrDqWaitFunc callbackBeforeMTE2{this};

            // Compute block-scoped matrix multiply-add
            mmadDkvKrDq(
                tokenXInt8TmpGm[gmOffsetA], layoutA,
                weightDkvKrDqGm[gmOffsetB], layoutB,
                ckvKrCq_Int32TmpGm[gmOffsetC], layoutC,
                tokenXInt8TmpGm[gmOffsetNextA], weightDkvKrDqGm[gmOffsetNextB],
                actualBlockShape, nextActualBlockShape, isFirstBlock, hasNextBlock,
                MakeCallback(&callbackBeforeMTE2));
        }
    }

    CATLASS_DEVICE
    void MatmulUqQr(uint32_t bs, uint32_t headNum) {
        Catlass::GemmCoord problemShape{bs, headNum * QK_D_DR, HCQ};
        BlockScheduler matmulBlockScheduler(problemShape, MakeCoord(L1TileShape2::M, L1TileShape2::N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops();
        MmadUqQr mmadUqQr(resource);
        LayoutA2 layoutA{bs, HCQ};
        LayoutB2 layoutB = LayoutB2::template MakeLayout<int8_t>(HCQ, headNum * QK_D_DR);
        LayoutC2 layoutC{bs, headNum * QK_D_DR};
        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < coreLoops; loopIdx += AscendC::GetBlockNum()) {
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            MatrixCoord offsetA{blockCoord.m() * L1TileShape2::M, blockCoord.k() * L1TileShape2::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape2::K, blockCoord.n() * L1TileShape2::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape2::M, blockCoord.n() * L1TileShape2::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA);
            int64_t gmOffsetB = layoutB.GetOffset(offsetB);
            int64_t gmOffsetC = layoutC.GetOffset(offsetC);

            bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
            bool hasNextBlock = false;
            GemmCoord nextBlockIdCoord;
            GemmCoord nextActualBlockShape;
            if (loopIdx + AscendC::GetBlockNum() < coreLoops) {
                hasNextBlock = true;
                nextBlockIdCoord = matmulBlockScheduler.GetBlockCoord(loopIdx + AscendC::GetBlockNum());
                nextActualBlockShape = matmulBlockScheduler.GetActualBlockShape(nextBlockIdCoord);
            }
            MatrixCoord offsetNextA{nextBlockIdCoord.m() * L1TileShape2::M, nextBlockIdCoord.k() * L1TileShape2::K};
            MatrixCoord offsetNextB{nextBlockIdCoord.k() * L1TileShape2::K, nextBlockIdCoord.n() * L1TileShape2::N};
            int64_t gmOffsetNextA = layoutA.GetOffset(offsetNextA);
            int64_t gmOffsetNextB = layoutB.GetOffset(offsetNextB);

            MmUqQrWaitFunc callbackBeforeMTE2{this};

            // Compute block-scoped matrix multiply-add
            mmadUqQr(
                cq_Int8TmpGm[gmOffsetA], layoutA,
                weightUqQrGm[gmOffsetB], layoutB,
                qcQr_Int32TmpGm[gmOffsetC], layoutC,
                cq_Int8TmpGm[gmOffsetNextA], weightUqQrGm[gmOffsetNextB],
                actualBlockShape, nextActualBlockShape, isFirstBlock, hasNextBlock,
                MakeCallback(&callbackBeforeMTE2));
        }
    }

    CATLASS_DEVICE
    void MatmulEinSum(uint32_t bs, uint32_t headNum) {
        Catlass::GemmCoord problemShape{bs, AXES_ALIGN_SIZE, QK_DIM};
        BlockScheduler matmulBlockScheduler(problemShape, MakeCoord(L1TileShape3::M, L1TileShape3::N));
        uint32_t coreLoops = matmulBlockScheduler.GetCoreLoops(); // BatchMatmul
        MmadEinSum mmadEinSum(resource);
        LayoutA3 layoutA{bs, QK_DIM, headNum * QK_D_DR};
        LayoutB3 layoutB = LayoutB3::template MakeLayout<T>(QK_DIM, AXES_ALIGN_SIZE);
        LayoutC3 layoutC{bs, AXES_ALIGN_SIZE, headNum * AXES_ALIGN_SIZE};
        for (uint32_t loopIdx = AscendC::GetBlockIdx(); loopIdx < headNum * coreLoops; loopIdx += AscendC::GetBlockNum()) {
            uint32_t batchIdx = loopIdx / coreLoops;
            // Compute block location
            GemmCoord blockCoord = matmulBlockScheduler.GetBlockCoord(loopIdx % coreLoops);
            GemmCoord actualBlockShape = matmulBlockScheduler.GetActualBlockShape(blockCoord);

            // Compute initial location in logical coordinates
            MatrixCoord offsetA{blockCoord.m() * L1TileShape3::M, blockCoord.k() * L1TileShape3::K};
            MatrixCoord offsetB{blockCoord.k() * L1TileShape3::K, blockCoord.n() * L1TileShape3::N};
            MatrixCoord offsetC{blockCoord.m() * L1TileShape3::M, blockCoord.n() * L1TileShape3::N};
            int64_t gmOffsetA = layoutA.GetOffset(offsetA) + batchIdx * QK_D_DR;
            int64_t gmOffsetB = layoutB.GetOffset(offsetB) + batchIdx * QK_DIM * AXES_ALIGN_SIZE;
            int64_t gmOffsetC = layoutC.GetOffset(offsetC) + batchIdx * AXES_ALIGN_SIZE;

            bool isFirstBlock = (loopIdx == AscendC::GetBlockIdx());
            bool hasNextBlock = false;
            uint32_t nextBatchIdx = 0;
            GemmCoord nextBlockIdCoord;
            GemmCoord nextActualBlockShape;
            if (loopIdx + AscendC::GetBlockNum() < headNum * coreLoops) {
                hasNextBlock = true;
                nextBatchIdx = (loopIdx + AscendC::GetBlockNum()) / coreLoops;
                nextBlockIdCoord = matmulBlockScheduler.GetBlockCoord((loopIdx + AscendC::GetBlockNum()) % coreLoops);
                nextActualBlockShape = matmulBlockScheduler.GetActualBlockShape(nextBlockIdCoord);
            }
            MatrixCoord offsetNextA{nextBlockIdCoord.m() * L1TileShape3::M, nextBlockIdCoord.k() * L1TileShape3::K};
            MatrixCoord offsetNextB{nextBlockIdCoord.k() * L1TileShape3::K, nextBlockIdCoord.n() * L1TileShape3::N};
            int64_t gmOffsetNextA = layoutA.GetOffset(offsetNextA) + nextBatchIdx * QK_D_DR;
            int64_t gmOffsetNextB = layoutB.GetOffset(offsetNextB) + nextBatchIdx * QK_DIM * AXES_ALIGN_SIZE;

            EinSumWaitFunc callbackBeforeMTE2{this};

            // Compute block-scoped matrix multiply-add
            mmadEinSum(qcQr_TmpGm[gmOffsetA], layoutA,
                    weightUkGm[gmOffsetB], layoutB,
                    queryOutGm[gmOffsetC], layoutC,
                    qcQr_TmpGm[gmOffsetNextA], weightUkGm[gmOffsetNextB],
                    actualBlockShape, nextActualBlockShape, isFirstBlock, hasNextBlock,
                    MakeCallback(&callbackBeforeMTE2));
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(MlaPreprocessKernelParams const &params) {
        // Get tiling parameters
        const MlaPreprocessTilingData *mpTilingData = &params.mpTilingData;
        uint32_t bs = mpTilingData->bs;
        uint32_t he = mpTilingData->he;
        uint32_t headNum = mpTilingData->headNum;
        s1 = params.workspace;
        s2 = s1 + get_s1_workspace_size(bs, he);
        s3 = s2 + get_s2_workspace_size(bs, headNum);
        s4 = s3 + get_s3_workspace_size(bs);
        s5 = s4 + get_s4_workspace_size(bs, headNum);

        // Represent the full gm
        weightDkvKrDqGm.SetGlobalBuffer((__gm__ int8_t *)params.weight_dkv_kr_dq);
        weightUqQrGm.SetGlobalBuffer((__gm__ int8_t *)params.weight_uq_qr);
        weightUkGm.SetGlobalBuffer((__gm__ T *)params.weight_uk);
        queryOutGm.SetGlobalBuffer((__gm__ T *)params.query_out);

        tokenXInt8TmpGm.SetGlobalBuffer((__gm__ int8_t *)s1);
        cq_Int8TmpGm.SetGlobalBuffer((__gm__ int8_t *)s1);
        ckvKrCq_Int32TmpGm.SetGlobalBuffer((__gm__ int32_t *)s2);
        ckvKrCq_TmpGm.SetGlobalBuffer((__gm__ T *)s3);
        qcQr_Int32TmpGm.SetGlobalBuffer((__gm__ int32_t *)s2);
        qcQr_TmpGm.SetGlobalBuffer((__gm__ T *)s4);

        MatmulDkvKrDq(bs, he);
        Arch::CrossCoreSetFlag<INTER_AICORE, PIPE_FIX>(flagMmAic);
        Arch::CrossCoreWaitFlag(flagMmAic);
        Arch::CrossCoreSetFlag<INNER_AICORE_AIC_AIV, PIPE_FIX>(flagMmAiv);

        MatmulUqQr(bs, headNum);
        Arch::CrossCoreSetFlag<INTER_AICORE, PIPE_FIX>(flagMmAic);
        Arch::CrossCoreWaitFlag(flagMmAic);
        Arch::CrossCoreSetFlag<INNER_AICORE_AIC_AIV, PIPE_FIX>(flagMmAiv);

        MatmulEinSum(bs, headNum);
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(MlaPreprocessKernelParams const &params) {
        // Get tiling parameters
        const MlaPreprocessTilingData *mpTilingData = &params.mpTilingData;
        uint32_t bs = mpTilingData->bs;
        uint32_t he = mpTilingData->he;
        uint32_t headNum = mpTilingData->headNum;
        uint32_t blockSize = mpTilingData->blockSize;
        float rmsnorm_epsilon_cq = mpTilingData->rmsnorm_epsilon_cq;
        float rmsnorm_epsilon_ckv = mpTilingData->rmsnorm_epsilon_ckv;
        s1 = params.workspace;
        s2 = s1 + get_s1_workspace_size(bs, he);
        s3 = s2 + get_s2_workspace_size(bs, headNum);
        s4 = s3 + get_s3_workspace_size(bs);
        s5 = s4 + get_s4_workspace_size(bs, headNum);

        // Get the memory offset address of the input on Global Memory
        AscendC::GlobalTensor<T> tokenXGm;
        tokenXGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(params.token_x));
        AscendC::GlobalTensor<T> rmsNormGammaCqGm;
        rmsNormGammaCqGm.SetGlobalBuffer((__gm__ T *)params.rmsNormGammaCq);
        AscendC::GlobalTensor<T> rmsNormGammaCkvGm;
        rmsNormGammaCkvGm.SetGlobalBuffer((__gm__ T *)params.rmsNormGammaCkv);
        AscendC::GlobalTensor<int64_t> cacheIndexGm;
        cacheIndexGm.SetGlobalBuffer((__gm__ int64_t *)params.cache_index);
        AscendC::GlobalTensor<T> ropeSinGm;
        ropeSinGm.SetGlobalBuffer((__gm__ T *)params.rope_sin);
        AscendC::GlobalTensor<T> ropeCosGm;
        ropeCosGm.SetGlobalBuffer((__gm__ T *)params.rope_cos);
        AscendC::GlobalTensor<T> kvCacheGm;
        kvCacheGm.SetGlobalBuffer((__gm__ T *)params.kv_cache);
        AscendC::GlobalTensor<T> krCacheGm;
        krCacheGm.SetGlobalBuffer((__gm__ T *)params.kr_cache);
        AscendC::GlobalTensor<float> scaleWDkvKrDq;
        scaleWDkvKrDq.SetGlobalBuffer((__gm__ float *)params.dequant_scale_w_dkv_kr_dq);
        AscendC::GlobalTensor<float> scaleWUqQrGm;
        scaleWUqQrGm.SetGlobalBuffer((__gm__ float *)params.dequant_scale_w_uq_qr);
        AscendC::GlobalTensor<T> queryRopeOutGm;
        queryRopeOutGm.SetGlobalBuffer((__gm__ T *)params.query_rope_out);

        AscendC::GlobalTensor<float> scaleGmTmp;
        scaleGmTmp.SetGlobalBuffer((__gm__ float *)s5);
        tokenXInt8TmpGm.SetGlobalBuffer((__gm__ int8_t *)s1);
        ckvKrCq_Int32TmpGm.SetGlobalBuffer((__gm__ int32_t *)s2);
        ckvKrCq_TmpGm.SetGlobalBuffer((__gm__ T *)s3);
        cq_Int8TmpGm.SetGlobalBuffer((__gm__ int8_t *)s1);
        qcQr_Int32TmpGm.SetGlobalBuffer((__gm__ int32_t *)s2);
        qcQr_TmpGm.SetGlobalBuffer((__gm__ T *)s4);

        // Split core
        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t rowWork = mpTilingData->rowWork; // 每个核处理多少行
        uint32_t rmsNormCore = mpTilingData->rmsNormCore; // 需要多少个核
        uint32_t rowWorkOffset = blockIdx * rowWork;

        uint32_t rowNum = (blockIdx == rmsNormCore - 1) ? bs - (rmsNormCore - 1) * rowWork : rowWork;
        if (blockIdx < rmsNormCore) {
            Quant quant(resource);
            quant(tokenXGm, tokenXInt8TmpGm, scaleGmTmp[rowWorkOffset], he, rowWorkOffset * he, rowWorkOffset * he, rowNum);
        }
        Arch::CrossCoreSetFlag<INTER_AICORE, PIPE_MTE3>(flagQuant);
        Arch::CrossCoreWaitFlag(flagQuant);
        Arch::CrossCoreSetFlag<INNER_AICORE_AIC_AIV, PIPE_MTE3>(flagMmDkvKrDq);

        // Go through each task.
        if (blockIdx < rmsNormCore) {
            RmsNormQuant rmsNormQuant(resource);
            rmsNormQuant(ckvKrCq_Int32TmpGm, scaleGmTmp[rowWorkOffset], scaleWDkvKrDq, rmsNormGammaCqGm, 
                        ckvKrCq_TmpGm, cq_Int8TmpGm, scaleGmTmp[bs + rowWorkOffset], 
                        rowWorkOffset * HCKV_DR_HCQ, rowWorkOffset * HCQ, rowNum, rmsnorm_epsilon_cq, flagMmAiv);
        }
        Arch::CrossCoreSetFlag<INTER_AICORE, PIPE_MTE3>(flagRmsNormQuant);
        Arch::CrossCoreWaitFlag(flagRmsNormQuant);
        Arch::CrossCoreSetFlag<INNER_AICORE_AIC_AIV, PIPE_MTE3>(flagMmUqQr);

        // RmsNormAndRopeConvergence1
        if (blockIdx < rmsNormCore) {
            RmsNormRopek rmsNormRopek(resource);
            rmsNormRopek(
                blockSize, rowNum, rmsnorm_epsilon_ckv, rmsNormGammaCkvGm, cacheIndexGm, ckvKrCq_TmpGm, ropeSinGm, ropeCosGm, kvCacheGm, krCacheGm, rowWorkOffset
            );
        }

        // Dequant
        if (blockIdx < rmsNormCore) {
            Dequant dequant(resource);
            dequant(
                qcQr_Int32TmpGm, scaleWUqQrGm, scaleGmTmp[bs + rowWorkOffset], 
                qcQr_TmpGm, headNum * QK_D_DR, rowWorkOffset * headNum * QK_D_DR, rowNum, flagMmAiv
            );
        }
        
        Arch::CrossCoreSetFlag<INTER_AICORE, PIPE_MTE3>(flagDequant);
        Arch::CrossCoreWaitFlag(flagDequant);
        Arch::CrossCoreSetFlag<INNER_AICORE_AIC_AIV, PIPE_MTE3>(flagEinSum);
        // RopeQ
        uint32_t realCore = mpTilingData->realCore;
        if (blockIdx < realCore) {
            uint32_t loopTime = (blockIdx == realCore - 1) ? mpTilingData->lastCoreLoopTime : mpTilingData->preCoreLoopTime;
            uint32_t lastLoopN = (blockIdx == realCore - 1) ? mpTilingData->lastCoreLoopNLast : mpTilingData->preCoreLoopNLast;
            Ropeq ropeq(resource, mpTilingData->maxNPerLoopForUb);
            ropeq(qcQr_TmpGm, ropeSinGm, ropeCosGm, queryRopeOutGm, headNum, loopTime,
                  lastLoopN, blockIdx * mpTilingData->nlCoreRun);
        }
    }

  private:
    friend class MmDkvKrDqWaitFunc;
    friend class MmUqQrWaitFunc;
    friend class EinSumWaitFunc;

    struct MmDkvKrDqWaitFunc {
        using MatmulKernel = MlaPreprocessKernel<Quant, RmsNormQuant, RmsNormRopek,
            Dequant, Ropeq, MmadDkvKrDq, MmadUqQr, MmadEinSum, BlockScheduler>;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreWaitFlag(ptr->flagMmDkvKrDq);
        }

        MatmulKernel *ptr{nullptr};
    };

    struct MmUqQrWaitFunc {
        using MatmulKernel = MlaPreprocessKernel<Quant, RmsNormQuant, RmsNormRopek,
            Dequant, Ropeq, MmadDkvKrDq, MmadUqQr, MmadEinSum, BlockScheduler>;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreWaitFlag(ptr->flagMmUqQr);
        }

        MatmulKernel *ptr{nullptr};
    };

    struct EinSumWaitFunc {
        using MatmulKernel = MlaPreprocessKernel<Quant, RmsNormQuant, RmsNormRopek,
            Dequant, Ropeq, MmadDkvKrDq, MmadUqQr, MmadEinSum, BlockScheduler>;

        CATLASS_DEVICE
        void operator()() const
        {
            Arch::CrossCoreWaitFlag(ptr->flagEinSum);
        }

        MatmulKernel *ptr{nullptr};
    };

    Arch::CrossCoreFlag flagQuant{FLAG_ID_QUANT};
    Arch::CrossCoreFlag flagMmDkvKrDq{FLAG_ID_MM_DKV_KR_DQ};
    Arch::CrossCoreFlag flagRmsNormQuant{FLAG_ID_RMSNORMQUANT};
    Arch::CrossCoreFlag flagDequant{FLAG_ID_DEQUANT};
    Arch::CrossCoreFlag flagMmUqQr{FLAG_ID_MM_UQ_QR};
    Arch::CrossCoreFlag flagEinSum{FLAG_ID_EIN_SUM};
    Arch::CrossCoreFlag flagMmAic{FLAG_ID_MMAIC};
    Arch::CrossCoreFlag flagMmAiv{FLAG_ID_MMAIV};

    AscendC::GlobalTensor<int8_t> tokenXInt8TmpGm;
    AscendC::GlobalTensor<int8_t> cq_Int8TmpGm;

    AscendC::GlobalTensor<int8_t> weightDkvKrDqGm;
    AscendC::GlobalTensor<int8_t> weightUqQrGm;
    AscendC::GlobalTensor<T> weightUkGm;

    AscendC::GlobalTensor<int32_t> qcQr_Int32TmpGm;  // = x * (wuq | wqr)
    AscendC::GlobalTensor<int32_t> ckvKrCq_Int32TmpGm;  // = x * (wdkv | wkr | dq)
    AscendC::GlobalTensor<T> ckvKrCq_TmpGm;  // = x * (wdkv | wkr | dq)

    AscendC::GlobalTensor<T> qcQr_TmpGm;
    AscendC::GlobalTensor<T> queryOutGm;

    GM_ADDR s1;
    GM_ADDR s2;
    GM_ADDR s3;
    GM_ADDR s4;
    GM_ADDR s5;
    Arch::Resource<ArchTag> resource;
};

template<uint8_t dataType, uint8_t cacheMode, uint8_t weightDkvKrDqFormat, uint8_t weightUqQrFormat, uint8_t weightUkFormat>
CATLASS_GLOBAL void MlaPreprocess(
    uint64_t fftsAddr,
    GM_ADDR token_x,
    GM_ADDR weight_dkv_kr_dq,
    GM_ADDR weight_uq_qr,
    GM_ADDR weight_uk,
    GM_ADDR rmsNormGammaCq,
    GM_ADDR rmsNormGammaCkv,
    GM_ADDR rope_sin,
    GM_ADDR rope_cos,
    GM_ADDR cache_index,
    GM_ADDR kv_cache,
    GM_ADDR kr_cache,
    GM_ADDR dequant_scale_x,
    GM_ADDR dequant_scale_w_dkv_kr_dq,
    GM_ADDR dequant_scale_w_uq_qr,
    GM_ADDR quant_scale_ckv,
    GM_ADDR quant_scale_ckr,
    GM_ADDR query_out,
    GM_ADDR query_rope_out,
    GM_ADDR dequant_scale_q_nope,
    GM_ADDR workspace,
    MlaPreprocessTilingData mpTilingData
) {
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;
    using Element = std::conditional_t<dataType == 0, half, bfloat16_t>;
    using DataType = Gemm::GemmType<Element, layout::RowMajor>;

    // EPILOGUE Block模块，实现Quant
    using Quant = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MPQuant, DataType>;
    // EPILOGUE Block模块，实现RmsNormQuant
    using RmsNormQuant = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MPRmsNormQuant, DataType>;
    // EPILOGUE Block模块，实现RmsNormRopek
    using RmsNormRopekPolicy = Epilogue::EpilogueAtlasA2MPRmsNormRopek<cacheMode>;
    using RmsNormRopek = Epilogue::Block::BlockEpilogue<RmsNormRopekPolicy, DataType>;
    // EPILOGUE Block模块，实现Dequant
    using Dequant = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MPDequant, DataType>;
    // EPILOGUE Block模块，实现RopeQ
    using Ropeq = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2MPRopeq, DataType>;

    // GEMM Block模块，实现Matmul
    using L1TileShape1 = GemmShape<96, 96, 1024>;
    using L0TileShape1 = GemmShape<96, 96, 256>;
    using DispatchPolicy = Gemm::MmadAtlasA2PreloadWeightWithCallback<true, true>;
    using A1Type = Gemm::GemmType<int8_t, layout::RowMajor>;
    using B1Type = Gemm::GemmType<int8_t, std::conditional_t<weightDkvKrDqFormat == 0, layout::RowMajor, layout::zN>>;
    using C1Type = Gemm::GemmType<int32_t, layout::RowMajor>;
    using MmadDkvKrDq = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape1, L0TileShape1, A1Type, B1Type, C1Type>;

    using L1TileShape2 = GemmShape<96, 256, 512>;
    using L0TileShape2 = GemmShape<96, 256, 128>;
    using A2Type = Gemm::GemmType<int8_t, layout::RowMajor>;
    using B2Type = Gemm::GemmType<int8_t, std::conditional_t<weightUqQrFormat == 0, layout::RowMajor, layout::zN>>;
    using C2Type = Gemm::GemmType<int32_t, layout::RowMajor>;
    using MmadUqQr = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape2, L0TileShape2, A2Type, B2Type, C2Type>;

    using L1TileShape3 = GemmShape<128, 256, 256>;
    using L0TileShape3 = GemmShape<128, 256, 64>;
    using A3Type = Gemm::GemmType<Element, layout::RowMajor>;
    using B3Type = Gemm::GemmType<Element, std::conditional_t<weightUkFormat == 0, layout::RowMajor, layout::zN>>;
    using C3Type = Gemm::GemmType<Element, layout::RowMajor>;
    using MmadEinSum = Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape3, L0TileShape3, A3Type, B3Type, C3Type>;
    // Swizzle offset is 3 and direction is 0.
    using BlockScheduler = typename Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    // Kernel level
    using MlaPreprocessKernel = MlaPreprocessKernel<Quant, RmsNormQuant, RmsNormRopek, Dequant, Ropeq,
                                                    MmadDkvKrDq, MmadUqQr, MmadEinSum, BlockScheduler>;
    MlaPreprocessKernelParams params{token_x, weight_dkv_kr_dq, weight_uq_qr, weight_uk, rmsNormGammaCq, rmsNormGammaCkv,
                                     rope_sin, rope_cos, cache_index, kv_cache, kr_cache, dequant_scale_x,
                                     dequant_scale_w_dkv_kr_dq, dequant_scale_w_uq_qr, quant_scale_ckv, quant_scale_ckr,
                                     query_out, query_rope_out, dequant_scale_q_nope, workspace, mpTilingData};

    // call kernel
    MlaPreprocessKernel mlaPreprocessKernel;
    mlaPreprocessKernel(params);
}