/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_MP_ROPEQ_HPP
#define CATLASS_EPILOGUE_BLOCK_MP_ROPEQ_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace Catlass::Epilogue::Block {

template <
    class DataType_
>
class BlockEpilogue <
    EpilogueAtlasA2MPRopeq, 
    DataType_
> {
public:
    using DispatchPolicy = EpilogueAtlasA2MPRopeq;
    // 芯片类型
    using ArchTag = typename DispatchPolicy::ArchTag;
    // 输入数据类型
    using T = typename DataType_::Element;

    static constexpr uint32_t ELE_NUM_FP16 = 16;        // 一个block fp16元素个数
    static constexpr uint32_t ELE_NUM_FP32 = 8;         // 一个block字节数 fp32元素个数
    static constexpr uint32_t D_SIZE = 128;
    static constexpr uint32_t ROPE_SIZE = 64;
    static constexpr uint32_t D_ROPE_SIZE = 192;
    static constexpr uint32_t ROTATE_STRIDE = 32;

    CATLASS_DEVICE
    BlockEpilogue()
    {}

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource, uint32_t maxNPerLoopForUb)
    {
        this->maxNPerLoopForUb = maxNPerLoopForUb;
        uint32_t dataNum = ROPE_SIZE * maxNPerLoopForUb;
        int64_t bufferOffset = 0;
        inputQ = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += dataNum * sizeof(T);
        inputQCastFP32 = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += dataNum * sizeof(float);
        reverseQ = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += dataNum * sizeof(float);
        inputCos = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += dataNum * sizeof(T);
        inputSin = resource.ubBuf.template GetBufferByByte<T>(bufferOffset);
        bufferOffset += dataNum * sizeof(T);
        inputCosCastFP32 = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += dataNum * sizeof(float);
        inputSinCastFP32 = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
        bufferOffset += dataNum * sizeof(float);
        negLocal = resource.ubBuf.template GetBufferByByte<float>(bufferOffset);
    }

    // 构建tensor -1 -1 -1 1 1 1
    CATLASS_DEVICE
    void ExpandNeg(const AscendC::LocalTensor<float> &tempBuf, uint32_t loopN)
    {
        for (uint32_t i = 0; i < ROTATE_STRIDE; ++i) {
            tempBuf.SetValue(i, (float)-1);
            tempBuf.SetValue(i + ROTATE_STRIDE, (float)1);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Copy(tempBuf[ROPE_SIZE], tempBuf, ROPE_SIZE, loopN - 1, {1, 1, headBlockLenFP32, 0});
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void CopyQGenReverseQ(AscendC::GlobalTensor<T> inputGm, const AscendC::LocalTensor<T> &tempBufQ, const AscendC::LocalTensor<float> &tempBufQCast,
                     const AscendC::LocalTensor<float> &tempBufRverseQ, uint64_t qOffset, uint16_t loopN)
    {
        // 搬入数据Q
        AscendC::DataCopy(tempBufQ, inputGm[qOffset], {loopN, headBlockLen, D_SIZE / ELE_NUM_FP16, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        // cast fp32
        AscendC::Cast(tempBufQCast, tempBufQ, AscendC::RoundMode::CAST_NONE, loopN * ROPE_SIZE);
        AscendC::PipeBarrier<PIPE_V>();

        uint64_t rsvdCnt = 0;
        AscendC::GatherMaskParams gatherMaskParams = {1, 1, 0, 0};
        uint32_t offset = 0;
        for (uint32_t i = 0;i < loopN;i ++) {
            GatherMask(tempBufRverseQ[offset], tempBufQCast[offset], 2, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            GatherMask(tempBufRverseQ[offset + ROTATE_STRIDE], tempBufQCast[offset], 1, true, ROPE_SIZE, gatherMaskParams, rsvdCnt);
            offset += ROPE_SIZE;
            AscendC::PipeBarrier<PIPE_V>();
        }
        // 搬入数据
        AscendC::DataCopy(tempBufQCast, tempBufRverseQ[ROTATE_STRIDE], {loopN, rotaryLen, rotaryLen, rotaryLen});
        AscendC::DataCopy(tempBufQCast[ROTATE_STRIDE], tempBufRverseQ, {loopN, rotaryLen, rotaryLen, rotaryLen});
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void CopyCosSin(const AscendC::LocalTensor<T> &tempBufCos, const AscendC::LocalTensor<T> &tempBufSin,
                    AscendC::GlobalTensor<T> cosGm, AscendC::GlobalTensor<T> sinGm, uint64_t localStartAddr,
                    uint64_t gmStartAddr, uint64_t repeatNum)
    {
        AscendC::DataCopy(tempBufCos[localStartAddr], cosGm[gmStartAddr], ROPE_SIZE);
        AscendC::DataCopy(tempBufSin[localStartAddr], sinGm[gmStartAddr], ROPE_SIZE);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Copy(tempBufCos[localStartAddr + ROPE_SIZE], tempBufCos[localStartAddr], ROPE_SIZE,
                      repeatNum - 1, {1, 1, headBlockLen, 0});
        AscendC::Copy(tempBufSin[localStartAddr + ROPE_SIZE], tempBufSin[localStartAddr], ROPE_SIZE,
                      repeatNum - 1, {1, 1, headBlockLen, 0});
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<T> inputGm, AscendC::GlobalTensor<T> sinGm, AscendC::GlobalTensor<T> cosGm, 
                    AscendC::GlobalTensor<T> queryRopeOutGm, uint32_t headNum, 
                    uint32_t loopTime, uint32_t lastLoopN, uint64_t startCoreLineIndex)
    {
        headBlockLen = static_cast<uint16_t>(ROPE_SIZE / ELE_NUM_FP16);
        headBlockLenFP32 = static_cast<uint16_t>(ROPE_SIZE / ELE_NUM_FP32);
        rotaryLen = static_cast<uint16_t>(ROTATE_STRIDE / ELE_NUM_FP32);

        // 生成 [maxNPerLoopForUb,head_dim] 的 neg
        ExpandNeg(negLocal, this->maxNPerLoopForUb);
        // 遍历处理每轮数据
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        for (uint32_t loopIndex = 0; loopIndex < loopTime; ++loopIndex) {
            uint16_t loopN = (loopIndex == loopTime - 1) ? lastLoopN : this->maxNPerLoopForUb;
            uint64_t startHead = startCoreLineIndex + loopIndex * this->maxNPerLoopForUb;
            uint64_t endHead = startHead + loopN;
            uint32_t dataCount = loopN * ROPE_SIZE;

            // 搬入数据Q
            uint64_t qOffset = startHead * D_ROPE_SIZE + D_SIZE;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            CopyQGenReverseQ(inputGm, inputQ, inputQCastFP32, reverseQ, qOffset, loopN);

            // 搬入数据cos/sin
            uint64_t startSinCosHeadIndex = startHead;
            uint64_t headRemain = startHead % headNum;
            uint64_t localStartAddr = 0;
            if (headRemain != 0) { // 需要前处理
                uint64_t preProcessHeadNum = headNum - headRemain;
                uint64_t needToProcesHead = preProcessHeadNum > loopN ? loopN : preProcessHeadNum;
                CopyCosSin(inputCos, inputSin, cosGm, sinGm, localStartAddr, (startSinCosHeadIndex / headNum) * ROPE_SIZE, needToProcesHead);
                startSinCosHeadIndex += needToProcesHead;
                localStartAddr += needToProcesHead * ROPE_SIZE;
            }
            // 循环迭代处理剩余数据
            if (startSinCosHeadIndex < endHead) {
                uint64_t startSinCosIndex = startSinCosHeadIndex / headNum;
                uint64_t endSinCosIndex = (endHead + headNum - 1) / headNum;
                for (uint32_t index = startSinCosIndex; index < endSinCosIndex; ++index) {
                    // 尾数处理
                    uint32_t repeatNum = index == endSinCosIndex - 1 ? endHead - index * headNum : headNum;
                    CopyCosSin(inputCos, inputSin, cosGm, sinGm, localStartAddr, index * ROPE_SIZE, repeatNum);
                    localStartAddr += ROPE_SIZE * headNum;
                }
            }
            AscendC::Cast(inputCosCastFP32, inputCos, AscendC::RoundMode::CAST_NONE, dataCount);
            AscendC::Cast(inputSinCastFP32, inputSin, AscendC::RoundMode::CAST_NONE, dataCount);
            AscendC::PipeBarrier<PIPE_V>();

            // 计算rope结果
            AscendC::Mul(inputQCastFP32, inputCosCastFP32, inputQCastFP32, dataCount);
            AscendC::Mul(reverseQ, negLocal, reverseQ, dataCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(reverseQ, inputSinCastFP32, reverseQ, dataCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(inputQCastFP32, reverseQ, inputQCastFP32, dataCount);
            AscendC::PipeBarrier<PIPE_V>();

            // 搬出rope结果
            AscendC::Cast(inputQ, inputQCastFP32, AscendC::RoundMode::CAST_RINT, dataCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(queryRopeOutGm[startHead * ROPE_SIZE], inputQ, dataCount);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    CATLASS_DEVICE
    void operator()(GM_ADDR input, GM_ADDR sin, GM_ADDR cos, GM_ADDR queryOut, GM_ADDR queryRopeOut, uint32_t headNum, 
                    uint32_t loopTime, uint32_t lastLoopN, uint64_t startCoreLineIndex)
    {
        AscendC::GlobalTensor<T> inputGm;
        AscendC::GlobalTensor<T> sinGm;
        AscendC::GlobalTensor<T> cosGm;
        AscendC::GlobalTensor<T> queryRopeOutGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(sin));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(cos));
        queryRopeOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(queryRopeOut));
        operator()(inputGm, sinGm, cosGm, queryRopeOutGm, headNum, loopTime, lastLoopN, startCoreLineIndex);
    }

private:
    AscendC::LocalTensor<T> inputQ;
    AscendC::LocalTensor<float> inputQCastFP32;
    AscendC::LocalTensor<float> reverseQ;
    AscendC::LocalTensor<T> inputCos;
    AscendC::LocalTensor<T> inputSin;
    AscendC::LocalTensor<float> inputCosCastFP32;
    AscendC::LocalTensor<float> inputSinCastFP32;
    AscendC::LocalTensor<float> negLocal;



    uint32_t maxNPerLoopForUb;
    uint16_t headBlockLen{0};
    uint16_t headBlockLenFP32{0};
    uint16_t rotaryLen{0};
};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_MP_ROPEQ_HPP