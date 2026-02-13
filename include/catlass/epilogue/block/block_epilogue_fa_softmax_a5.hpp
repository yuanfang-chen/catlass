/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

template <
    class L1TileShape_,
    class ElementP_,
    class ElementS_,
    class ElementMask_,
    class TileCopy_,
    bool ATTENTION_MASK_FLAG_
>
class BlockEpilogue<
    EpilogueAscend950FASoftmax<ATTENTION_MASK_FLAG_>,
    L1TileShape_,
    ElementP_,
    ElementS_,
    ElementMask_,
    TileCopy_
> {
public:
    using DispatchPolicy = EpilogueAscend950FASoftmax<ATTENTION_MASK_FLAG_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using ElementP = ElementP_;
    using ElementS = ElementS_;
    using ElementMask = ElementMask_;
    using TileCopy = TileCopy_;
    using LayoutTagMask = typename TileCopy::LayoutTagMask;
    using LayoutTagP = typename TileCopy::LayoutTagP;
    using CopyGmToUbMask = typename TileCopy::CopyGmToUbMask;

    static constexpr uint32_t S1_BASE_SIZE = tla::get<0>(L1TileShape{});
    static constexpr uint32_t S2_BASE_SIZE = tla::get<1>(L1TileShape{});
    static constexpr bool ATTENTION_MASK_FLAG = ATTENTION_MASK_FLAG_;
    static constexpr int32_t HALF_S1_BASE_SIZE = S1_BASE_SIZE >> 1;
    static constexpr int32_t HALF_VEC_SIZE = HALF_S1_BASE_SIZE * sizeof(ElementS);
    static constexpr int32_t HALF_MASK_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementMask);
    static constexpr int32_t HALF_SCM_BLOCK_SIZE = HALF_S1_BASE_SIZE * S2_BASE_SIZE * sizeof(ElementP);
    static constexpr uint32_t ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(ElementP);

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource, ElementS scaleValue_, uint32_t &ubBufAddrStart)
    {
        scaleValue = scaleValue_;
        expSumUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        nowMaxUb = resource.ubBuf.template GetBufferByByte<ElementS>(ubBufAddrStart);
        ubBufAddrStart += HALF_VEC_SIZE;
        for (uint32_t i = 0; i < TASK_NUM2; i++) {
            vf1OutUbList[i] = resource.ubBuf.template GetBufferByByte<ElementP>(ubBufAddrStart);
            ubBufAddrStart += HALF_SCM_BLOCK_SIZE;
            if constexpr (ATTENTION_MASK_FLAG) {
                attenMaskUbList[i] = resource.ubBuf.template GetBufferByByte<ElementMask>(ubBufAddrStart);
                ubBufAddrStart += HALF_MASK_BLOCK_SIZE;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }

    template <class TensorDst, class TensorSrc, class TensorMask>
    CATLASS_DEVICE void operator()(
        TensorDst &vf1OutL1,
        AscendC::LocalTensor<ElementS>&sumUb,
        AscendC::LocalTensor<ElementS>&lastMaxUb,
        AscendC::LocalTensor<ElementS>&expMaxUb,
        TensorSrc &bmm1Res, 
        TensorMask attenMaskGm,
        bool isUpdate,
        int8_t taskIdMod2,
        uint64_t MM1_RES_INTRA_EVENT,
        uint64_t SYNC_V1_C2_FLAG
    )
    {     
        uint32_t m = tla::get<0>(bmm1Res.shape());
        uint32_t n = tla::get<1>(bmm1Res.shape());
        uint32_t blockStride = AscendC::CeilDivision(m, ELE_NUM_PER_C0) * ELE_NUM_PER_C0;
        auto vf1UbLayout = tla::MakeLayout(
            tla::MakeShape(
                tla::MakeShape(m, tla::Int<1>{}),
                tla::MakeShape(
                    tla::Int<ELE_NUM_PER_C0>{},
                    AscendC::CeilDivision(S2_BASE_SIZE, tla::Int<ELE_NUM_PER_C0>{})
                )
            ),
            tla::MakeStride(
                tla::MakeStride(tla::Int<ELE_NUM_PER_C0>{}, tla::Int<ELE_NUM_PER_C0>{} * m),
                tla::MakeStride(tla::Int<1>{}, blockStride * ELE_NUM_PER_C0)
            )
        );
        auto vf1OutUb = tla::MakeTensor(
            vf1OutUbList[taskIdMod2],
            vf1UbLayout,
            Arch::PositionUB{}
        );

        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementS));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        int16_t mLoops = AscendC::CeilDivision(m, vlSize) - 1;
        uint32_t tailM = (m - 1) % vlSize + 1;
        uint32_t nPadding = (tailN + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;

        __ubuf__ ElementP *outputAddr = (__ubuf__ ElementP *)vf1OutUb.data().GetPhyAddr();
        __ubuf__ ElementS *inputAddr = (__ubuf__ ElementS *)bmm1Res.data().GetPhyAddr();
        __ubuf__ ElementMask *maskUbAddr;
        __ubuf__ ElementS *lastMaxUbAddr;
        __ubuf__ ElementS *nowMaxUbAddr;
        __ubuf__ ElementS *expSumUbAddr;
        if constexpr (ATTENTION_MASK_FLAG) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(taskIdMod2);
            auto layoutUb = tla::MakeLayout(
                tla::MakeShape(m, n),
                tla::MakeStride(n, tla::Int<1>{})
            );
            auto attenMaskUb = tla::MakeTensor(
                attenMaskUbList[taskIdMod2],
                layoutUb,
                Arch::PositionUB{}
            );
            copyGm2UbMask(attenMaskUb, attenMaskGm);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(taskIdMod2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(taskIdMod2);
            maskUbAddr = (__ubuf__ ElementMask *)attenMaskUb.data().GetPhyAddr();
        }

        if (isUpdate) {
            lastMaxUbAddr = (__ubuf__ ElementS *)lastMaxUb.GetPhyAddr();
            nowMaxUbAddr = (__ubuf__ ElementS *)nowMaxUb.GetPhyAddr();
            expSumUbAddr = (__ubuf__ ElementS *)expSumUb.GetPhyAddr();
        } else {
            nowMaxUbAddr = (__ubuf__ ElementS *)lastMaxUb.GetPhyAddr();
            expSumUbAddr = (__ubuf__ ElementS *)sumUb.GetPhyAddr();
        }

        ComputeMaskandScale<ElementS, S2_BASE_SIZE, ATTENTION_MASK_FLAG>(
            inputAddr, maskUbAddr, nowMaxUbAddr, m, nLoops, tailN, nPadding, scaleValue);

        if constexpr (ATTENTION_MASK_FLAG) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(taskIdMod2);
        }

        if (isUpdate) {
            UpdateMax<ElementS>(nowMaxUbAddr, lastMaxUbAddr, mLoops, tailM);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        if constexpr (AscendC::IsSameType<ElementP, float>::value) {
            ComputeExpSubSum32<ElementP, ElementS, S2_BASE_SIZE>(
                outputAddr, inputAddr, nowMaxUbAddr, expSumUbAddr, m, nLoops + 1, blockStride);
        } else {
            constexpr int16_t unrollVlSize = vlSize << 1;
            nLoops = AscendC::CeilDivision(n, unrollVlSize);
            tailN = n % unrollVlSize;
            int16_t nTailLoop = nLoops;
            if (tailN <= vlSize && tailN > 0) {
                nLoops = nLoops - 1;
            }
            ComputeExpSubSum16<ElementP, ElementS, S2_BASE_SIZE>(
                outputAddr, inputAddr, nowMaxUbAddr, expSumUbAddr, m, nLoops, nTailLoop, blockStride);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(taskIdMod2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(taskIdMod2);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(MM1_RES_INTRA_EVENT);

        if (likely(m != 0)) {
            using CopyUbToL1P = Tile::CopyUb2L1Tla<ArchTag, decltype(vf1OutUb), TensorDst>;
            CopyUbToL1P copyUb2L1P;
            copyUb2L1P(vf1OutL1, vf1OutUb);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(SYNC_V1_C2_FLAG);

        if (isUpdate) {
            __ubuf__ ElementS *sumUbAddr = (__ubuf__ ElementS *)sumUb.GetPhyAddr();
            __ubuf__ ElementS *expMaxUbAddr = (__ubuf__ ElementS *)expMaxUb.GetPhyAddr();
            UpdateExpSumAndExpMax<ElementS>(
                sumUbAddr, expMaxUbAddr, lastMaxUbAddr, expSumUbAddr, nowMaxUbAddr, mLoops, tailM);
        }
    }

private:
    static constexpr uint32_t TASK_NUM2 = 2;
    static constexpr int32_t SYNC_MODE = 4;
    static constexpr int64_t BLOCK_BYTES = 32;
    static constexpr uint32_t REPEAT_STRIDE = 1;
    static constexpr float MIN_VALUE = -1000000;
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    static constexpr uint32_t DOUBLE_FLOAT_REP_SIZE = 128;

    ElementS scaleValue;
    AscendC::LocalTensor<uint8_t> attenMaskUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementP> vf1OutUbList[TASK_NUM2];
    AscendC::LocalTensor<ElementS> expSumUb;
    AscendC::LocalTensor<ElementS> nowMaxUb;
    CopyGmToUbMask copyGm2UbMask;

    template <typename ElementS, uint16_t S2BaseSize, bool HasAtten = false>
    __simd_vf__ inline void ComputeMaskandScale(__ubuf__ ElementS *srcUb, __ubuf__ uint8_t *maskUb,
        __ubuf__ ElementS *newMaxUb, uint16_t m, uint16_t nLoops, uint32_t tailN, uint32_t nPadding, ElementS dScale)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> minVreg;
        RegTensor<float> srcVreg;
        RegTensor<float> maxSrcVreg;
        RegTensor<float> maxTmpVreg;
        UnalignReg maxUreg;
        MaskReg pregCompare;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailN = UpdateMask<uint32_t>(tailN);

        Duplicate(minVreg, MIN_VALUE);
        for (uint16_t i = 0; i < m; ++i) {
            Duplicate(maxSrcVreg, MIN_VALUE);
            for (uint16_t j = 0; j < nLoops; ++j) {
                LoadAlign(srcVreg, srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                Muls(srcVreg, srcVreg, dScale, pregFull);
                if constexpr (HasAtten) {
                    LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(
                        pregCompare, (__ubuf__ uint32_t *&)maskUb, FLOAT_REP_SIZE);
                    Select(srcVreg, minVreg, srcVreg, pregCompare);
                }
                StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(
                    srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE, srcVreg, pregFull);
                Max(maxSrcVreg, maxSrcVreg, srcVreg, pregFull);
            }
            LoadAlign(srcVreg, srcUb + i * S2BaseSize + nLoops * FLOAT_REP_SIZE);
            Muls(srcVreg, srcVreg, dScale, pregFull);
            if constexpr (HasAtten) {
                LoadAlign<uint32_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_DS>(
                    pregCompare, (__ubuf__ uint32_t *&)maskUb, nPadding);
                Select(srcVreg, minVreg, srcVreg, pregCompare);
            }
            Select(srcVreg, srcVreg, minVreg, pregTailN);
            StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(
                srcUb + i * S2BaseSize + nLoops * FLOAT_REP_SIZE, srcVreg, pregFull);
            Max(maxSrcVreg, maxSrcVreg, srcVreg, pregFull);

            ReduceMax(maxTmpVreg, maxSrcVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(newMaxUb, maxTmpVreg, maxUreg, 1);
        }
        vstas(maxUreg, newMaxUb, 0, POST_UPDATE);
    }

    template <typename ElementS>
    __simd_vf__ inline void UpdateMax(
        __ubuf__ ElementS *nowMaxUb, __ubuf__ ElementS *lastMaxUb, uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> nowMaxVreg;
        RegTensor<float> lastMaxVreg;
        RegTensor<float> maxVreg;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailM = UpdateMask<float>(tailM);
        for (uint16_t i = 0; i < mLoops; ++i) {
            LoadAlign(lastMaxVreg, lastMaxUb + i * FLOAT_REP_SIZE);
            LoadAlign(nowMaxVreg, nowMaxUb + i * FLOAT_REP_SIZE);
            Max(maxVreg, nowMaxVreg, lastMaxVreg, pregFull);
            StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb + i * FLOAT_REP_SIZE, maxVreg, pregFull);
        }
        LoadAlign(lastMaxVreg, lastMaxUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(nowMaxVreg, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        Max(maxVreg, nowMaxVreg, lastMaxVreg, pregTailM);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(nowMaxUb + mLoops * FLOAT_REP_SIZE, maxVreg, pregTailM);
    }

    template <typename ElementP, typename ElementS, uint16_t S2BaseSize>
    __simd_vf__ inline void ComputeExpSubSum32(__ubuf__ ElementP *expUb, __ubuf__ ElementS *srcUb,
        __ubuf__ ElementS *nowMaxUb, __ubuf__ ElementS *expSumUb, uint16_t m, uint16_t nLoops, uint32_t blockStride)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> srcVreg;
        RegTensor<float> expVreg;
        RegTensor<float> expSumVreg;
        RegTensor<float> maxVreg;
        UnalignReg expSumUreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxVreg, nowMaxUb + i);
            Duplicate(expSumVreg, 0);
            for (uint16_t j = 0; j < nLoops; ++j) {
                LoadAlign(srcVreg, srcUb + srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                FusedExpSub(expVreg, srcVreg, maxVreg, pregFull);
                Add(expSumVreg, expSumVreg, expVreg, pregFull);
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    expUb, expVreg, blockStride, REPEAT_STRIDE, pregFull);
            }
            ReduceSum(expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, expSumVreg, expSumUreg, 1);
        }
        vstas(expSumUreg, expSumUb, 0, POST_UPDATE);
    }

    template <typename ElementP, typename ElementS, uint16_t S2BaseSize>
    __simd_vf__ inline void ComputeExpSubSum16(__ubuf__ ElementP *expUb, __ubuf__ ElementS *srcUb,
        __ubuf__ ElementS *nowMaxUb, __ubuf__ ElementS *expSumUb,
        uint16_t m, uint16_t nLoops, uint16_t nTailLoop, uint32_t blockStride)
    {
        using namespace AscendC::MicroAPI;
        constexpr static CastTrait castTraitZero = {
            RegLayout::ZERO,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };

        constexpr static CastTrait castTraitOne = {
            RegLayout::ONE,
            SatMode::SAT,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_ROUND,
        };
        RegTensor<float> srcVreg0;
        RegTensor<float> srcVreg1;
        RegTensor<float> expVreg;
        RegTensor<float> expVreg0;
        RegTensor<float> expVreg1;
        RegTensor<float> expSumVreg;
        RegTensor<float> maxVreg;

        RegTensor<ElementP> expDstVreg0;
        RegTensor<ElementP> expDstVreg1;
        RegTensor<ElementP> expDstVreg;

        UnalignReg expSumUreg;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregFull16 = CreateMask<uint16_t, MaskPattern::ALL>();
        for (uint16_t i = 0; i < m; ++i) {
            LoadAlign<ElementS, LoadDist::DIST_BRC_B32>(maxVreg, nowMaxUb + i);
            Duplicate(expSumVreg, 0);
            for (uint16_t j = 0; j < nLoops; ++j) {
                LoadAlign<ElementS, LoadDist::DIST_DINTLV_B32>(
                    srcVreg0, srcVreg1, srcUb + i * S2BaseSize + j * DOUBLE_FLOAT_REP_SIZE);
                FusedExpSub(expVreg0, srcVreg0, maxVreg, pregFull);
                FusedExpSub(expVreg1, srcVreg1, maxVreg, pregFull);
                Add(expVreg, expVreg0, expVreg1, pregFull);
                Add(expSumVreg, expSumVreg, expVreg, pregFull);
                Cast<ElementP, ElementS, castTraitZero>(expDstVreg0, expVreg0, pregFull);
                Cast<ElementP, ElementS, castTraitOne>(expDstVreg1, expVreg1, pregFull);
                Or((RegTensor<uint16_t>&)expDstVreg, 
                    (RegTensor<uint16_t>&)expDstVreg0, (RegTensor<uint16_t>&)expDstVreg1,
                    pregFull16);
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    expUb, expDstVreg, blockStride, REPEAT_STRIDE, pregFull16);
            }
            for (uint16_t j = nLoops; j < nTailLoop; ++j) {
                LoadAlign(srcVreg0, srcUb + i * S2BaseSize + j * FLOAT_REP_SIZE);
                FusedExpSub(expVreg, srcVreg0, maxVreg, pregFull);
                Add(expSumVreg, expSumVreg, expVreg, pregFull);
                Cast<ElementP, ElementS, castTraitZero>(expDstVreg, expVreg, pregFull);
                DeInterleave(expDstVreg0, expDstVreg1, expDstVreg, expDstVreg);
                StoreAlign<ElementP, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(
                    expUb, expDstVreg0, blockStride, REPEAT_STRIDE, pregFull16);
            }
            ReduceSum(expSumVreg, expSumVreg, pregFull);
            StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(expSumUb, expSumVreg, expSumUreg, 1);
        }
        vstas(expSumUreg, expSumUb, 0, POST_UPDATE);
    }

    template <typename ElementS>
    __simd_vf__ inline void UpdateExpSumAndExpMax(__ubuf__ ElementS *sumUb, __ubuf__ ElementS *expMaxUb,
        __ubuf__ ElementS *maxUb, __ubuf__ ElementS *expSumUb, __ubuf__ ElementS *nowMaxUb,
        uint16_t mLoops, uint32_t tailM)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> nowMaxVreg;
        RegTensor<float> lastMaxVreg;
        RegTensor<float> expMaxVreg;
        RegTensor<float> lastExpSumVreg;
        RegTensor<float> brcExpSumVreg;
        RegTensor<float> updateExpSumVreg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregTailM = UpdateMask<float>(tailM);
        for (int16_t i = 0; i < mLoops; ++i) {
            LoadAlign(lastMaxVreg, maxUb + i * FLOAT_REP_SIZE);
            LoadAlign(nowMaxVreg, nowMaxUb + i * FLOAT_REP_SIZE);
            FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxVreg, pregFull);
            StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(expMaxUb + i * FLOAT_REP_SIZE, expMaxVreg, pregFull);
            StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(maxUb + i * FLOAT_REP_SIZE, nowMaxVreg, pregFull);

            LoadAlign(lastExpSumVreg, sumUb + i * FLOAT_REP_SIZE);
            LoadAlign(brcExpSumVreg, expSumUb + i * FLOAT_REP_SIZE);
            Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregFull);
            Add(updateExpSumVreg, updateExpSumVreg, brcExpSumVreg, pregFull);
            StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(sumUb + i * FLOAT_REP_SIZE, updateExpSumVreg, pregFull);
        }
        LoadAlign(lastMaxVreg, maxUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(nowMaxVreg, nowMaxUb + mLoops * FLOAT_REP_SIZE);
        FusedExpSub(expMaxVreg, lastMaxVreg, nowMaxVreg, pregTailM);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(expMaxUb + mLoops * FLOAT_REP_SIZE, expMaxVreg, pregTailM);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(maxUb + mLoops * FLOAT_REP_SIZE, nowMaxVreg, pregTailM);

        LoadAlign(lastExpSumVreg, sumUb + mLoops * FLOAT_REP_SIZE);
        LoadAlign(brcExpSumVreg, expSumUb + mLoops * FLOAT_REP_SIZE);
        Mul(updateExpSumVreg, expMaxVreg, lastExpSumVreg, pregTailM);
        Add(updateExpSumVreg, updateExpSumVreg, brcExpSumVreg, pregTailM);
        StoreAlign<ElementS, StoreDist::DIST_NORM_B32>(sumUb + mLoops * FLOAT_REP_SIZE, updateExpSumVreg, pregTailM);
    }
};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_FA_SOFTMAX_A5