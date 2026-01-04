/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_RMS_NORM_AND_ROPE_CONVERGENCE_HPP
#define CATLASS_GEMM_BLOCK_RMS_NORM_AND_ROPE_CONVERGENCE_HPP

#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/epilogue/tile/copy_gm_to_ub.hpp"
#include "catlass/epilogue/tile/copy_ub_to_gm.hpp"

namespace Catlass::Epilogue::Block {

template <
    uint8_t CACHE_MODE_,
    class DataType_
>
class BlockEpilogue <
    EpilogueAtlasA2MPRmsNormRopek<
        CACHE_MODE_
    >, 
    DataType_
> {
public:
    using DispatchPolicy = EpilogueAtlasA2MPRmsNormRopek<CACHE_MODE_>;
    // 芯片类型
    using ArchTag = typename DispatchPolicy::ArchTag;
    // 输入数据类型
    using T = typename DataType_::Element;

    static constexpr uint8_t CACHE_MODE = DispatchPolicy::CACHE_MODE;
    static constexpr uint8_t CACHE_MODE_PA_BSND = 0;      // 双入双出
    static constexpr uint8_t CACHE_MODE_PA_NZ = 1;        // 高性能cache（双入双出、NZ存储）

    static constexpr uint8_t EVEN_PATTERN = 1;
    static constexpr uint8_t ODD_PATTERN = 2;
    static constexpr uint32_t MM1_OUT_SIZE = 2112;
    static constexpr uint32_t ROPE_SIZE = 64;
    static constexpr uint32_t HCKV_ROPE_SIZE = 576;
    static constexpr uint32_t C0_SIZE = 16;
    static constexpr uint32_t HCKV_SIZE = 512;
    static constexpr uint32_t MAX_BATCH_SIZE = 4096;
    static constexpr uint32_t LOG2_64 = 6;
    static constexpr uint32_t NUM_PER_REP_FP32 = 64;
    static constexpr float HCKV_FACTOR = 1.0f / 512.0f;

    CATLASS_DEVICE
    BlockEpilogue()
    {}

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource)
    {
        int64_t bufferOffset = 0;
        srcTensor = resource.ubBuf.template GetBufferByByte<T>(0);
        bufferOffset += HCKV_ROPE_SIZE * sizeof(T);
        gammaTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += HCKV_SIZE * sizeof(T);
        sinTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(T);
        cosTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(T);
        slotMappingTensor = resource.ubBuf.template GetBufferByByte<int64_t>(bufferOffset);
        bufferOffset += MAX_BATCH_SIZE * sizeof(int64_t);
        rmsNormTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCKV_SIZE * sizeof(float);
        squareTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCKV_SIZE * sizeof(float);
        gammaFp32 = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCKV_SIZE * sizeof(float);
        ropeKTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(float);
        ropeKRevertTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(float);
        rotateTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(float);
        cosFloatTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(float);
        sinFloatTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += ROPE_SIZE * sizeof(float);
        outTmpTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += HCKV_ROPE_SIZE * sizeof(T);
        reduceTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
    }

    CATLASS_DEVICE
    void ReduceSumCustom(const AscendC::LocalTensor<float> &dstLocal,
                         const AscendC::LocalTensor<float> &srcLocal,
                         int32_t count)
    {
        int32_t repeatTimes = count >> LOG2_64;
        AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, 0};
        Add(srcLocal, srcLocal[NUM_PER_REP_FP32], srcLocal, NUM_PER_REP_FP32, repeatTimes - 1, repeatParams);
        AscendC::PipeBarrier<PIPE_V>();
        WholeReduceSum(dstLocal, srcLocal, NUM_PER_REP_FP32, 1, 1, 1, AscendC::DEFAULT_REPEAT_STRIDE);
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void operator()(
        const uint32_t blockSize, const uint32_t rowWork, float epsilon, AscendC::GlobalTensor<T> gammaGm, 
        AscendC::GlobalTensor<int64_t> slotMappingGm, AscendC::GlobalTensor<T> inputGm, AscendC::GlobalTensor<T> sinGm, 
        AscendC::GlobalTensor<T> cosGm, AscendC::GlobalTensor<T> kvCacheGm, AscendC::GlobalTensor<T> krCacheGm, 
        uint64_t rowStart)
    {
        AscendC::DataCopy(gammaTensor, gammaGm, HCKV_SIZE);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        Cast(gammaFp32, gammaTensor, AscendC::RoundMode::CAST_NONE, HCKV_SIZE);
        AscendC::DataCopyPad(slotMappingTensor, slotMappingGm[rowStart],
                             AscendC::DataCopyExtParams(1, rowWork * sizeof(int64_t), 0, 0, 0),
                             AscendC::DataCopyPadExtParams<int64_t>(false, 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

        AscendC::DataCopyExtParams kvCacheExt(HCKV_SIZE / C0_SIZE, C0_SIZE * sizeof(T), 0, (blockSize * C0_SIZE - C0_SIZE) * sizeof(T), 0);
        AscendC::DataCopyExtParams krCacheExt(ROPE_SIZE / C0_SIZE, C0_SIZE * sizeof(T), 0, (blockSize * C0_SIZE - C0_SIZE) * sizeof(T), 0);
        uint64_t offset = rowStart * MM1_OUT_SIZE;
        for (uint64_t loop = 0; loop < rowWork; ++loop) {
            int64_t slotValue = slotMappingTensor.GetValue(loop);
            if (slotValue < 0) {
                continue;
            }
            AscendC::DataCopy(srcTensor, inputGm[offset], HCKV_ROPE_SIZE);
            AscendC::DataCopy(sinTensor, sinGm[(rowStart + loop) * ROPE_SIZE], ROPE_SIZE);
            AscendC::DataCopy(cosTensor, cosGm[(rowStart + loop) * ROPE_SIZE], ROPE_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            /* RmsNorm start */
            Cast(rmsNormTensor, srcTensor, AscendC::RoundMode::CAST_NONE, HCKV_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(squareTensor, rmsNormTensor, rmsNormTensor, HCKV_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSumCustom(reduceTensor, squareTensor, HCKV_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float rms = 1.0f / sqrt(reduceTensor.GetValue(0) * HCKV_FACTOR + epsilon);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::PipeBarrier<PIPE_V>();
            Muls(rmsNormTensor, rmsNormTensor, rms, HCKV_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(rmsNormTensor, rmsNormTensor, gammaFp32, HCKV_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(outTmpTensor, rmsNormTensor, AscendC::RoundMode::CAST_RINT, HCKV_SIZE);
            /* RmsNorm end */
            /* Rope K start */
            uint64_t revertOffset = ROPE_SIZE / 2;
            Cast(rotateTensor, srcTensor[HCKV_SIZE], AscendC::RoundMode::CAST_NONE, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();

            uint64_t rsvdCnt = 0;
            AscendC::GatherMaskParams gatherMaskParams = {1, 1, 0, 0};
            // ropeKTensor -> 偶数|奇数
            GatherMask(ropeKTensor, rotateTensor, EVEN_PATTERN, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            GatherMask(ropeKTensor[revertOffset], rotateTensor, ODD_PATTERN, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            // ropeKRevertTensor -> 奇数|偶数
            GatherMask(ropeKRevertTensor, rotateTensor, ODD_PATTERN, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            GatherMask(ropeKRevertTensor[revertOffset], rotateTensor, EVEN_PATTERN, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            AscendC::PipeBarrier<PIPE_V>();

            Duplicate(rotateTensor, static_cast<float>(-1), revertOffset);
            Duplicate(rotateTensor[revertOffset], static_cast<float>(1), revertOffset);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(cosFloatTensor, cosTensor, AscendC::RoundMode::CAST_NONE, ROPE_SIZE);
            Cast(sinFloatTensor, sinTensor, AscendC::RoundMode::CAST_NONE, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(ropeKTensor, cosFloatTensor, ropeKTensor, ROPE_SIZE);
            Mul(ropeKRevertTensor, sinFloatTensor, ropeKRevertTensor, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(ropeKRevertTensor, rotateTensor, ropeKRevertTensor, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Add(ropeKRevertTensor, ropeKTensor, ropeKRevertTensor, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(outTmpTensor[HCKV_SIZE], ropeKRevertTensor, AscendC::RoundMode::CAST_RINT, ROPE_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            /* Rope K end */
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if constexpr (CACHE_MODE == CACHE_MODE_PA_NZ) {
                uint32_t outer_idx = slotValue / blockSize;
                uint32_t inner_idx = slotValue % blockSize;
                uint64_t kvCacheStartNz = outer_idx * blockSize * HCKV_SIZE + inner_idx * C0_SIZE;
                uint64_t krCacheStartNz = outer_idx * blockSize * ROPE_SIZE + inner_idx * C0_SIZE;
                // nope:T nz
                DataCopyPad(kvCacheGm[kvCacheStartNz], outTmpTensor, kvCacheExt);
                // rope:T nz
                DataCopyPad(krCacheGm[krCacheStartNz], outTmpTensor[HCKV_SIZE], krCacheExt);
            } else {
                // kvCache
                DataCopy(kvCacheGm[slotValue * HCKV_SIZE], outTmpTensor, HCKV_SIZE);
                // krCache
                DataCopy(krCacheGm[slotValue * ROPE_SIZE], outTmpTensor[HCKV_SIZE], ROPE_SIZE);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            offset += MM1_OUT_SIZE;
        }
    }

private:
    AscendC::LocalTensor<T> srcTensor;
    AscendC::LocalTensor<T> gammaTensor;
    AscendC::LocalTensor<T> sinTensor;
    AscendC::LocalTensor<T> cosTensor;
    AscendC::LocalTensor<int64_t> slotMappingTensor;
    AscendC::LocalTensor<float> rmsNormTensor;
    AscendC::LocalTensor<float> squareTensor;
    AscendC::LocalTensor<float> gammaFp32;
    AscendC::LocalTensor<float> ropeKTensor;
    AscendC::LocalTensor<float> ropeKRevertTensor;
    AscendC::LocalTensor<float> rotateTensor;
    AscendC::LocalTensor<float> cosFloatTensor;
    AscendC::LocalTensor<float> sinFloatTensor;
    AscendC::LocalTensor<float> reduceTensor;
    AscendC::LocalTensor<T> outTmpTensor;
};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_RMS_NORM_ROPEK_HPP