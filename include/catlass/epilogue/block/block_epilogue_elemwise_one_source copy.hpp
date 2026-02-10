/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_ELEMWISE_ONE_SOURCE_AFTER_L0C2UB_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_ELEMWISE_ONE_SOURCE_AFTER_L0C2UB_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Epilogue::Block {

template <
    class ElementC_,
    class ElementX_,
    class ElementD_,
    class TileElemWiseEpilogue_,
    class TileCopy_
>
class BlockEpilogue <
    EpilogueAtlasA2ElemWiseOneSourceAfterL0c2ub,
    ElementC_,
    ElementX_,
    ElementD_,
    TileElemWiseEpilogue_,
    TileCopy_
> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA2ElemWiseOneSourceAfterL0c2ub;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementC = ElementC_; 
    using ElementX = ElementX_;
    using ElementD = ElementD_;
    using TileCopy = TileCopy_;

    using LayoutX = typename TileCopy::LayoutX;
    using LayoutD = typename TileCopy::LayoutD;

    using TileElemWiseEpilogue = TileElemWiseEpilogue_;

    static constexpr uint32_t COMPUTE_LENGTH = TileElemWiseEpilogue::COMPUTE_LENGTH;
    static constexpr uint32_t OPERANDS_NUM = DispatchPolicy::OPERANDS_NUM;

    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(ElementC);

    // Check the element type of C, X and D
    static_assert(std::is_same_v<ElementC, ElementD> && std::is_same_v<ElementX, ElementD>,
        "Element type of C, X and D must be the same");
    using ElementCompute = ElementD;

    // Check the layout type of C, X and D
    static_assert(tla::detail::isRowMajor<LayoutX>::value || tla::detail::isRowMajor<LayoutD>::value,
        "Layout of C, X and D must be RowMajor");

    // Check if ArchTag is matched
    static_assert(std::is_same_v<typename TileElemWiseEpilogue::ArchTag, ArchTag>, "Tile epilogue's ArchTag mismatch");

    // Epilogue params definition
    struct Params {
        GM_ADDR ptrX;
        LayoutX layoutX;
        GM_ADDR ptrD;
        LayoutD layoutD;

        CATLASS_HOST_DEVICE
        Params() {}

        CATLASS_HOST_DEVICE
        Params(GM_ADDR ptrX_, LayoutX const &layoutX_, GM_ADDR ptrD_, LayoutD const &layoutD_)
            : ptrX(ptrX_), layoutX(layoutX_), ptrD(ptrD_), layoutD(layoutD_) {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource, Params const &params, uint32_t sharedUbSize) : params(params)
    {
        ubX = resource.ubBuf.template GetBufferByByte<ElementX>(sharedUbSize);
        ubD = resource.ubBuf.template GetBufferByByte<ElementD>(sharedUbSize + COMPUTE_LENGTH * sizeof(ElementX));

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockEpilogue()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    template <class TensorC, class TensorX, class TensorD>
    CATLASS_DEVICE
    void operator() (TensorC &tensorBlockC, TensorX &tensorBlockX, TensorD &tensorBlockD, MatrixCoord const &actualBlockShape)
    {
        uint32_t strideInUb = RoundUp(actualBlockShape.column(), ELE_NUM_PER_BLK);
        uint32_t tileRow = COMPUTE_LENGTH / strideInUb;
        uint32_t loopsNum = CeilDiv(actualBlockShape.row(), tileRow);
    
        using CopyGmToUbX = typename TileCopy_::template CopyGmToUbX<TensorX>;
        using CopyUbToGmD = typename TileCopy_::template CopyUbToGmD<TensorD>;
        CopyGmToUbX copyGmToUbX;
        CopyUbToGmD copyUbToGmD;

        for (uint32_t loopIdx = 0; loopIdx < loopsNum; ++loopIdx) {

            uint32_t actualRow = AscendC::Std::min(tileRow, actualBlockShape.row() - loopIdx * tileRow);

            auto tensorSubBlockX = GetTile(
                tensorBlockX, tla::MakeCoord(loopIdx * tileRow, 0),
                tla::MakeShape(actualRow, actualBlockShape.column())
            );

            auto tensorSubBlockD = GetTile(
                tensorBlockD, tla::MakeCoord(loopIdx * tileRow, 0),
                tla::MakeShape(actualRow, actualBlockShape.column())
            );

            auto tensorUbC = GetTile(
                tensorBlockC, tla::MakeCoord(loopIdx * tileRow, 0),
                tla::MakeShape(actualRow, actualBlockShape.column())
            );

            auto layoutComputeInUb = tla::MakeLayout(
                tla::MakeShape(actualRow, actualBlockShape.column()), tla::MakeStride(strideInUb, tla::Int<1>{})
            );
            auto tensorUbX = tla::MakeTensor(ubX, layoutComputeInUb, Arch::PositionUB{});
            auto tensorUbD = tla::MakeTensor(ubD, layoutComputeInUb, Arch::PositionUB{});

            // Copy the data of X
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            copyGmToUbX(tensorUbX, tensorSubBlockX);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            tileEpilogue(tensorUbD, tensorUbC, tensorUbX);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // Copy the data of D
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            copyUbToGmD(tensorSubBlockD, tensorUbD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

private:
    Params params;
    AscendC::LocalTensor<ElementX> ubX;
    AscendC::LocalTensor<ElementD> ubD;
    TileElemWiseEpilogue tileEpilogue;
};

}  // namespace Catlass::Epilogue::Block

#endif  // CATLASS_EPILOGUE_BLOCK_EPILOGUE_ELEMWISE_ONE_SOURCE_AFTER_L0C2UB_HPP
