/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_RMS_NORM_QUANT_HPP
#define CATLASS_EPILOGUE_BLOCK_RMS_NORM_QUANT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace Catlass::Epilogue::Block {

template <
    class DataType_
>
class BlockEpilogue <
    EpilogueAtlasA2MPRmsNormQuant, 
    DataType_
> {
public:
    using DispatchPolicy = EpilogueAtlasA2MPRmsNormQuant;
    // 芯片类型
    using ArchTag = typename DispatchPolicy::ArchTag;
    // 输入数据类型
    using T = typename DataType_::Element;

    static constexpr uint32_t NUM_PER_REP_FP32 = 64; // ONE_REPEAT_BYTE_SIZE / sizeof(float);
    static constexpr uint32_t LOG2_64 = 6;
    static constexpr uint32_t MM1_OUT_SIZE = 2112;
    static constexpr uint32_t HCKV_DR = 512 + 64;
    static constexpr uint32_t HCQ_SIZE = 1536;
    static constexpr uint32_t HCQ_STRIDE = HCKV_DR;
    static constexpr uint32_t TOKEN_COUNT = 4 * 1024;
    static constexpr float HCQ_FACTOR = 1.0f / 1536.0f;
    static constexpr float MAX_INT8_VALUE = 127.0f;

    CATLASS_DEVICE
    BlockEpilogue()
    {}

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource)
    {
        int64_t bufferOffset = 0;
        inputTensor = resource.ubBuf.template GetBufferByByte<int32_t>(bufferOffset);
        inputFloat = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += MM1_OUT_SIZE * sizeof(float);
        perChannelDescaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += MM1_OUT_SIZE * sizeof(float);
        inputDescaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += TOKEN_COUNT * sizeof(float);
        srcTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += MM1_OUT_SIZE * sizeof(T);
        srcFloat = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(float);
        squareTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(float);
        gammaTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(T);
        gammaFloat = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(float);
        absTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(float);
        outputDescaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += TOKEN_COUNT * sizeof(float);
        halfTensor = resource.ubBuf.template GetBufferByByte<half>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(half);
        dstTensor = resource.ubBuf.template GetBufferByByte<int8_t>(bufferOffset);
        bufferOffset += HCQ_SIZE * sizeof(int8_t);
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
    void ReduceMaxCustom(const AscendC::LocalTensor<float> &dstLocal,
                         const AscendC::LocalTensor<float> &srcLocal,
                         int32_t count)
    {
        int32_t repeatTimes = count >> LOG2_64;
        AscendC::BinaryRepeatParams repeatParams = {1, 1, 1, 0, AscendC::DEFAULT_REPEAT_STRIDE, 0};
        Max(srcLocal, srcLocal[NUM_PER_REP_FP32], srcLocal, NUM_PER_REP_FP32, repeatTimes - 1, repeatParams);
        AscendC::PipeBarrier<PIPE_V>();
        WholeReduceMax(dstLocal, srcLocal, NUM_PER_REP_FP32, 1, 1, 1, AscendC::DEFAULT_REPEAT_STRIDE, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
        void operator()(AscendC::GlobalTensor<int32_t> inputGm,  AscendC::GlobalTensor<float> inputDescaleGm, 
                        AscendC::GlobalTensor<float> perChannelDescaleGm, AscendC::GlobalTensor<T> gammaGm, 
                        AscendC::GlobalTensor<T> dequantOutputGmTensor, AscendC::GlobalTensor<int8_t> outputGmTensor, AscendC::GlobalTensor<float> outputDescaleGm, 
                        uint64_t gmOffset, uint64_t gmOutOffset, uint32_t rowWork, float epsilon, Arch::CrossCoreFlag flagMmAiv)
    {
        AscendC::DataCopy(perChannelDescaleTensor, perChannelDescaleGm, MM1_OUT_SIZE);
        AscendC::DataCopy(gammaTensor, gammaGm, HCQ_SIZE);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        Cast(gammaFloat, gammaTensor, AscendC::RoundMode::CAST_NONE, HCQ_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopyPad(inputDescaleTensor, inputDescaleGm, 
                             AscendC::DataCopyExtParams(1, rowWork * sizeof(float), 0, 0, 0),
                             AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        Arch::CrossCoreWaitFlag(flagMmAiv);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        uint64_t offset = gmOffset;
        uint64_t outOffset = gmOutOffset;
        for (uint64_t pid = 0; pid < rowWork; pid ++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            /* Dequant start */
            AscendC::DataCopy(inputTensor, inputGm[offset], MM1_OUT_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(inputFloat, inputTensor, AscendC::RoundMode::CAST_NONE, MM1_OUT_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(inputFloat, inputFloat, perChannelDescaleTensor, MM1_OUT_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            float perTokenDescale = inputDescaleTensor.GetValue(pid);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::Muls(inputFloat, inputFloat, perTokenDescale, MM1_OUT_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(srcTensor, inputFloat, AscendC::RoundMode::CAST_RINT, MM1_OUT_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            // Dequant CopyOut
            // AscendC::DataCopy(dequantOutputGmTensor[offset], srcTensor, MM1_OUT_SIZE);
            AscendC::DataCopy(dequantOutputGmTensor[offset], srcTensor, HCKV_DR);

            Cast(srcFloat, srcTensor[HCQ_STRIDE], AscendC::RoundMode::CAST_NONE, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(squareTensor, srcFloat, srcFloat, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceSumCustom(reduceTensor, squareTensor, HCQ_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float factor = 1.0f / sqrt(reduceTensor.GetValue(0) * HCQ_FACTOR + epsilon);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Muls(srcFloat, srcFloat, factor, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Mul(srcFloat, srcFloat, gammaFloat, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            /* Quant start */
            Abs(absTensor, srcFloat, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceMaxCustom(reduceTensor, absTensor, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float scaleOut = reduceTensor.GetValue(0) / MAX_INT8_VALUE;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Muls(srcFloat, srcFloat, 1.0f / scaleOut, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            outputDescaleTensor.SetValue(pid, scaleOut);
            Cast(halfTensor, srcFloat, AscendC::RoundMode::CAST_NONE, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(dstTensor, halfTensor, AscendC::RoundMode::CAST_RINT, HCQ_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outputGmTensor[outOffset], dstTensor, HCQ_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            offset += MM1_OUT_SIZE;
            outOffset += HCQ_SIZE;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(outputDescaleGm, outputDescaleTensor, AscendC::DataCopyExtParams(1, rowWork * sizeof(float), 0, 0, 0));
    }

    CATLASS_DEVICE
    void operator()(float epsilon, GM_ADDR gamma, GM_ADDR inputDescale, GM_ADDR outputDescale, 
                    GM_ADDR perChannelDescale, GM_ADDR input, GM_ADDR output, GM_ADDR dequantOutput, uint64_t gmOffset, 
                    uint64_t gmOutOffset, uint32_t rowWork, Arch::CrossCoreFlag flagMmAiv)
    {
        AscendC::GlobalTensor<int32_t> inputGm;
        AscendC::GlobalTensor<float> perChannelDescaleGm;
        AscendC::GlobalTensor<float> inputDescaleGm;
        AscendC::GlobalTensor<T> gammaGm;
        AscendC::GlobalTensor<int8_t> outputGmTensor;
        AscendC::GlobalTensor<T> dequantOutputGmTensor;
        AscendC::GlobalTensor<float> outputDescaleGm;

        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input));
        perChannelDescaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(perChannelDescale));
        inputDescaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(inputDescale));
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gamma));
        outputGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(output));
        dequantOutputGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dequantOutput));
        outputDescaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(outputDescale));
        operator()(inputGm, inputDescaleGm, perChannelDescaleGm, gammaGm, dequantOutputGmTensor, outputGmTensor, outputDescaleGm, gmOffset, gmOutOffset, rowWork, epsilon, flagMmAiv);
    }

private:
    AscendC::LocalTensor<int32_t> inputTensor;
    AscendC::LocalTensor<float> inputFloat;
    AscendC::LocalTensor<float> perChannelDescaleTensor;
    AscendC::LocalTensor<float> inputDescaleTensor;
    AscendC::LocalTensor<T> srcTensor;
    AscendC::LocalTensor<float> srcFloat;
    AscendC::LocalTensor<float> squareTensor;
    AscendC::LocalTensor<T> gammaTensor;
    AscendC::LocalTensor<float> gammaFloat;
    AscendC::LocalTensor<float> absTensor;
    AscendC::LocalTensor<float> outputDescaleTensor;
    AscendC::LocalTensor<half> halfTensor;
    AscendC::LocalTensor<int8_t> dstTensor;
    AscendC::LocalTensor<float> reduceTensor;


};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_RMS_NORM_QUANT_HPP