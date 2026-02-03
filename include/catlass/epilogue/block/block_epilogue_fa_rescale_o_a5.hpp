/**
* This program is free software, you can redistribute it and/or modify.
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_A5
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_A5

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace Catlass::Epilogue::Block {

template <
    class L1TileShape_,
    class ElementO_,
    class ElementOTmp_,
    class TileCopy_
>
class BlockEpilogue<
    EpilogueAtlasA5FARescaleO,
    L1TileShape_,
    ElementO_,
    ElementOTmp_,
    TileCopy_
>
{
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA5FARescaleO;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementO = ElementO_;
    using ElementOTmp = ElementOTmp_;
    using L1TileShape = L1TileShape_;
    using TileCopy = TileCopy_;
    using LayoutTagO = typename TileCopy::LayoutTagO;
    using LayoutTagOTmp = typename TileCopy::LayoutTagOTmp;
    using CopyUbToGmO = typename TileCopy::CopyUbToGmO;

    static constexpr uint32_t S1_BASE_SIZE = tla::get<0>(L1TileShape{});
    static constexpr uint32_t D_BASE_SIZE = tla::get<2>(L1TileShape{});
    static constexpr uint32_t VEC2_UB_SIZE = S1_BASE_SIZE / 2 * D_BASE_SIZE * sizeof(ElementOTmp);

    CATLASS_DEVICE
    void Init(Arch::Resource<ArchTag>& resource, uint32_t& ubBufAddrStart)
    {
        vf2OutUb = resource.ubBuf.template GetBufferByByte<ElementOTmp>(ubBufAddrStart);
        ubBufAddrStart += VEC2_UB_SIZE;
    }

    template<class TensorDst, class TensorSrc>
    CATLASS_DEVICE void operator()(
        TensorDst &attenOutGm,
        const AscendC::LocalTensor<ElementOTmp> &expMaxUb, 
        const AscendC::LocalTensor<ElementOTmp> &sumUb,
        TensorSrc &bmm2Res, 
        bool isFirstLoop,
        bool isLastUpdate,
        uint64_t pvReady
    )
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        uint32_t m = tla::get<0>(bmm2Res.shape());
        uint32_t n = tla::get<1>(bmm2Res.shape());
        constexpr int16_t vlSize = static_cast<int16_t>(AscendC::GetVecLen() / sizeof(ElementOTmp));
        int16_t nLoops = AscendC::CeilDivision(n, vlSize) - 1;
        uint32_t tailN = (n - 1) % vlSize + 1;
        
        __ubuf__ float * vec2ResUbAddr = (__ubuf__ ElementOTmp *) vf2OutUb.GetPhyAddr();
        __ubuf__ float * bmm2UbAddr = (__ubuf__ ElementOTmp *) bmm2Res.data().GetPhyAddr();
        __ubuf__ float * expMaxUbAddr = (__ubuf__ ElementOTmp *) expMaxUb.GetPhyAddr();
        __ubuf__ float * sumUbAddr = (__ubuf__ ElementOTmp *) sumUb.GetPhyAddr();
        
        if (isFirstLoop){
            DataCopy(vf2OutUb, bmm2Res.data(), m * n);
        } else if(!isLastUpdate){
            FlashUpdateNew<ElementOTmp, D_BASE_SIZE>(vec2ResUbAddr, bmm2UbAddr, expMaxUbAddr, m, nLoops, tailN);
        } else{
            FlashUpdateLastNew<ElementOTmp, D_BASE_SIZE>(vec2ResUbAddr, bmm2UbAddr, expMaxUbAddr, sumUbAddr, m, nLoops, tailN);
        } 
        AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(pvReady);

        if (isFirstLoop && isLastUpdate){
            LastDivNew<ElementOTmp, D_BASE_SIZE>(vec2ResUbAddr, bmm2UbAddr, sumUbAddr, m, nLoops, tailN);
        }
        if (isLastUpdate){
            AscendC::LocalTensor<ElementO> attenOut;
            attenOut.SetAddr(vf2OutUb.address_);
            AscendC::Cast(attenOut, vf2OutUb, AscendC::RoundMode::CAST_ROUND, m * D_BASE_SIZE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            auto layoutUb = tla::MakeLayout(
                tla::MakeShape(m, n),
                tla::MakeStride(D_BASE_SIZE, tla::Int<1>{})
            );
            auto attenOutUb = tla::MakeTensor(attenOut, layoutUb, Arch::PositionUB{});
            CopyUb2GmO(attenOutGm, attenOutUb);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    }

private:
    AscendC::LocalTensor<ElementOTmp> vf2OutUb;
    CopyUbToGmO CopyUb2GmO;
    static constexpr int32_t SYNC_MODE = 4; 
    static constexpr uint32_t FLOAT_REP_SIZE = 64;
    
    template <class T, uint16_t DBaseSize>
    __simd_vf__ inline void FlashUpdateNew(__ubuf__ T *updateUb,  __ubuf__ T *curUb,
        __ubuf__ T *expMaxUb, uint16_t m, uint16_t nLoops, uint32_t tailN)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_n = UpdateMask<float>(tailN);

        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i);  // [m,8]
            for (uint16_t j = 0; j < nLoops; ++j) {
                DataCopy(vreg_input_pre, updateUb + i * DBaseSize + j * FLOAT_REP_SIZE);
                DataCopy(vreg_input_cur, curUb + i * DBaseSize + j * FLOAT_REP_SIZE);
                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                DataCopy<T, StoreDist::DIST_NORM_B32>(
                    updateUb + i * DBaseSize + j * FLOAT_REP_SIZE, vreg_add, preg_all);
            }
            DataCopy(vreg_input_pre, updateUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE);
            DataCopy(vreg_input_cur, curUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE);
            Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_tail_n);
            Add(vreg_add, vreg_mul, vreg_input_cur, preg_tail_n);
            DataCopy<T, StoreDist::DIST_NORM_B32>(
                updateUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE, vreg_add, preg_tail_n);
        }
    }
    template <class T, uint16_t DBaseSize>
    __simd_vf__ inline void FlashUpdateLastNew(__ubuf__ T *updateUb,  __ubuf__ T *curUb, __ubuf__ T *expMaxUb,
        __ubuf__ T *expSumUb, uint16_t m, uint16_t nLoops, uint32_t tailN)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;
        RegTensor<float> vreg_div;
        RegTensor<float> vreg_exp_sum;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_n = UpdateMask<float>(tailN);

        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i);
            DataCopy<T, LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i);
            for (uint16_t j = 0; j < nLoops; ++j) {
                DataCopy(vreg_input_pre, updateUb + i * DBaseSize + j * FLOAT_REP_SIZE);
                DataCopy(vreg_input_cur, curUb + i * DBaseSize + j * FLOAT_REP_SIZE);
                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                Div(vreg_div, vreg_add, vreg_exp_sum, preg_all);
                DataCopy<T, StoreDist::DIST_NORM_B32>(
                    updateUb + i * DBaseSize + j * FLOAT_REP_SIZE, vreg_div, preg_all);
            }
            DataCopy(vreg_input_pre, updateUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE);
            DataCopy(vreg_input_cur, curUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE);
            Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_tail_n);
            Add(vreg_add, vreg_mul, vreg_input_cur, preg_tail_n);
            Div(vreg_div, vreg_add, vreg_exp_sum, preg_tail_n);
            DataCopy<T, StoreDist::DIST_NORM_B32>(
                updateUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE, vreg_div, preg_tail_n);
        }
    }
    template <class T, uint16_t DBaseSize>
    __simd_vf__ inline void LastDivNew(__ubuf__ T *updateUb,  __ubuf__ T *curUb, __ubuf__ T *expSumUb,
        uint16_t m, uint16_t nLoops, uint32_t tailN)
    {
        using namespace AscendC::MicroAPI;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_div;
        RegTensor<float> vreg_exp_sum;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_n = UpdateMask<float>(tailN);
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i);
            for (uint16_t j = 0; j < nLoops; ++j) {
                DataCopy(vreg_input_cur, curUb + i * DBaseSize + j * FLOAT_REP_SIZE);
                Div(vreg_div, vreg_input_cur, vreg_exp_sum, preg_all);
                DataCopy<T, StoreDist::DIST_NORM_B32>(
                    updateUb + i * DBaseSize + j * FLOAT_REP_SIZE, vreg_div, preg_all);
            }
            DataCopy(vreg_input_cur, curUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE);
            Div(vreg_div, vreg_input_cur, vreg_exp_sum, preg_tail_n);
            DataCopy<T, StoreDist::DIST_NORM_B32>(
                updateUb + i * DBaseSize + nLoops * FLOAT_REP_SIZE, vreg_div, preg_tail_n);
        }
    }
};
}

#endif // CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_A5