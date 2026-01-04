/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_MP_DEQUANT_HPP
#define CATLASS_EPILOGUE_BLOCK_MP_DEQUANT_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace Catlass::Epilogue::Block {

template <
    class DataType_
>
class BlockEpilogue <
    EpilogueAtlasA2MPDequant, 
    DataType_
> {
public:
    using DispatchPolicy = EpilogueAtlasA2MPDequant;
    // 芯片类型
    using ArchTag = typename DispatchPolicy::ArchTag;
    // 输出数据类型
    using T = typename DataType_::Element;

    static constexpr uint32_t DATA_COUNT = 12 * 1024;
    static constexpr uint32_t TOKEN_COUNT = 4 * 1024;

    CATLASS_DEVICE
    BlockEpilogue()
    {}

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource)
    {
        int64_t bufferOffset = 0;
        inputTensor = resource.ubBuf.template GetBufferByByte<int32_t>(bufferOffset);
        inputFloat = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += DATA_COUNT * sizeof(int32_t);
        descaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += DATA_COUNT * sizeof(float);
        perTokenDescaleTensor = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += TOKEN_COUNT * sizeof(float);
        outputTensor = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<int32_t> inputGm, AscendC::GlobalTensor<float> descaleGm, 
                    AscendC::GlobalTensor<float> perTokenDescaleGm, AscendC::GlobalTensor<T> outputGm,
                    uint32_t numCol, uint64_t gmOffset, uint32_t rowWork, Arch::CrossCoreFlag flagMmAiv)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::DataCopyPad(perTokenDescaleTensor, perTokenDescaleGm, 
                            AscendC::DataCopyExtParams(1, rowWork * sizeof(float), 0, 0, 0),
                            AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        Arch::CrossCoreWaitFlag(flagMmAiv);
        for (uint32_t col = 0; col < numCol; col += DATA_COUNT) {
            uint32_t colNum = numCol - col < DATA_COUNT ? numCol - col : DATA_COUNT;
            uint64_t offset = gmOffset + col;
            uint32_t pid = 0;
            while (pid < rowWork) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                if (pid == 0) {
                    AscendC::DataCopy(descaleTensor, descaleGm[col], colNum);
                }
                AscendC::DataCopy(inputTensor, inputGm[offset], colNum);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(inputFloat, inputTensor, AscendC::RoundMode::CAST_NONE, colNum);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(inputFloat, inputFloat, descaleTensor, colNum);
                AscendC::PipeBarrier<PIPE_V>();

                float perTokenDescale = perTokenDescaleTensor.GetValue(pid);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::Muls(inputFloat, inputFloat, perTokenDescale, colNum);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Cast(outputTensor, inputFloat, AscendC::RoundMode::CAST_RINT, colNum);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                // Dequant CopyOut
                AscendC::DataCopy(outputGm[offset], outputTensor, colNum);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                pid ++;
                offset += numCol;
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    CATLASS_DEVICE
    void operator()(GM_ADDR input, GM_ADDR descale, GM_ADDR perTokenDescale, GM_ADDR output,
                    uint32_t numCol, uint64_t gmOffset, uint32_t rowWork, Arch::CrossCoreFlag flagMmAiv)
    {
        AscendC::GlobalTensor<int32_t> inputGm;
        AscendC::GlobalTensor<float> descaleGm;
        AscendC::GlobalTensor<float> perTokenDescaleGm;
        AscendC::GlobalTensor<T> outputGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(input));
        descaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(descale));
        perTokenDescaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(perTokenDescale));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output));
        operator()(inputGm, descaleGm, perTokenDescaleGm, outputGm, numCol, gmOffset, rowWork, flagMmAiv);
    }
private:
    AscendC::LocalTensor<int32_t> inputTensor;
    AscendC::LocalTensor<float> inputFloat;
    AscendC::LocalTensor<float> descaleTensor;
    AscendC::LocalTensor<float> perTokenDescaleTensor;
    AscendC::LocalTensor<T> outputTensor;


};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_MP_DEQUANT_HPP