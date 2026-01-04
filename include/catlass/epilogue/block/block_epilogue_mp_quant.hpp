/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_QUANT_HPP
#define CATLASS_EPILOGUE_BLOCK_QUANT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace Catlass::Epilogue::Block {

template <class DataType_>
class BlockEpilogue <EpilogueAtlasA2MPQuant, DataType_> {
public:
    using DispatchPolicy = EpilogueAtlasA2MPQuant;
    // 芯片类型
    using ArchTag = typename DispatchPolicy::ArchTag;
    // 输入数据类型
    using T = typename DataType_::Element;

    static constexpr uint32_t BLOCK_SIZE = 32;
    static constexpr uint32_t NUM_PER_REP_FP32 = 64;
    static constexpr uint32_t LOG2_64 = 6;
    static constexpr uint32_t HIDDTEN_STATE = 7168;
    static constexpr float MAX_INT8_VALUE = 127.0f;

    CATLASS_DEVICE
    BlockEpilogue()
    {}

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource)
    {
        int64_t bufferOffset = 0;
        inputTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += HIDDTEN_STATE * sizeof(T);
        inputFloat = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HIDDTEN_STATE * sizeof(float);
        absTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += HIDDTEN_STATE * sizeof(float);
        maxTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += BLOCK_SIZE;
        halfTensor = resource.ubBuf.template GetBufferByByte<half>(bufferOffset);
        outputTensor = resource.ubBuf.template GetBufferByByte<int8_t>(bufferOffset);
        bufferOffset += HIDDTEN_STATE * sizeof(half);
        scaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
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
    void operator()(AscendC::GlobalTensor<T> inputGm, AscendC::GlobalTensor<int8_t> outputGm, AscendC::GlobalTensor<float> scaleGm, uint32_t numCol, 
                    uint64_t gmOffset, uint64_t gmOutOffset, uint32_t rowWork)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        uint64_t offset = gmOffset;
        uint64_t outOffset = gmOutOffset;
        for (uint64_t pid = 0; pid < rowWork; pid ++) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(inputTensor, inputGm[offset], numCol);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            Cast(inputFloat, inputTensor, AscendC::RoundMode::CAST_NONE, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            Abs(absTensor, inputFloat, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            ReduceMaxCustom(maxTensor, absTensor, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float scaleOut = maxTensor.GetValue(0) / MAX_INT8_VALUE;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Muls(inputFloat, inputFloat, 1.0f / scaleOut, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            scaleTensor.SetValue(pid, scaleOut);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            Cast(halfTensor, inputFloat, AscendC::RoundMode::CAST_NONE, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(outputTensor, halfTensor, AscendC::RoundMode::CAST_RINT, numCol);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outputGm[outOffset], outputTensor, numCol);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            offset += numCol;
            outOffset += numCol;
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(scaleGm, scaleTensor, AscendC::DataCopyExtParams(1, rowWork * sizeof(float), 0, 0, 0));
    }

    CATLASS_DEVICE
    void operator()(GM_ADDR input, GM_ADDR output, GM_ADDR scale, uint32_t numCol, 
                    uint64_t gmOffset, uint64_t gmOutOffset, uint32_t rowWork)
    {
        AscendC::GlobalTensor<T> inputGm;
        AscendC::GlobalTensor<int8_t> outputGm;
        AscendC::GlobalTensor<float> scaleGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(output));
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale));
        operator()(inputGm, outputGm, scaleGm, numCol, gmOffset, gmOutOffset, rowWork);
    }
private:
    AscendC::LocalTensor<T> inputTensor;
    AscendC::LocalTensor<float> inputFloat;
    AscendC::LocalTensor<float> absTensor;
    AscendC::LocalTensor<float> maxTensor;
    AscendC::LocalTensor<half> halfTensor;
    AscendC::LocalTensor<int8_t> outputTensor;
    AscendC::LocalTensor<float> scaleTensor;


};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_QUANT_HPP