/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_SYMM_GEMM_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_SYMM_GEMM_HPP

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm/helper.hpp"

namespace Catlass::Epilogue::Block {

template <
    class ArchTag,
    class GmType
>
struct Transpose {
    static_assert(DEPENDENT_FALSE<ArchTag>, "Unsupported transpose, can not find the specialization.");
};

template <class Element>
struct Transpose<Arch::AtlasA2, Gemm::GemmType<Element, layout::RowMajor>> {
    static constexpr uint32_t ELE_NUM_PER_BLK = BYTE_PER_BLK / sizeof(Element);
    static constexpr uint32_t TRANS_BLK = 16;      // TransDataTo5HD单次repeat只支持16个datablock(32B)

    CATLASS_DEVICE
    Transpose(MatrixCoord shape)
    {
        rowAlign = RoundUp<TRANS_BLK>(shape.row());        // 行方向对齐约束16
        colAlign = RoundUp<ELE_NUM_PER_BLK>(shape.column());  // 列方向对齐block
    };

    CATLASS_DEVICE
    void operator()(
        AscendC::LocalTensor<Element> const &dstTensor,
        AscendC::LocalTensor<Element> const &srcTensor)
    {
        uint8_t repeatTimes = colAlign / ELE_NUM_PER_BLK;
        uint16_t dstRepStride = repeatTimes == 1 ? 0 : rowAlign;
        uint16_t srcRepStride = repeatTimes == 1 ? 0 : 1;
        AscendC::TransDataTo5HDParams params(false, false, repeatTimes, dstRepStride, srcRepStride);
        // 行方向每16行做循环,列方向用repeat
        for (uint64_t i = 0; i < rowAlign / TRANS_BLK; i++) {
            uint64_t srcLocalList[TRANS_BLK];
            for (uint64_t j = 0; j < TRANS_BLK; ++j) {
                uint64_t offset = i * TRANS_BLK * colAlign + j * colAlign;
                srcLocalList[j] = reinterpret_cast<uint64_t>(srcTensor[offset].GetPhyAddr());
            }
            uint64_t dstLocalList[TRANS_BLK];
            if constexpr (std::is_same_v<Element, float>) {
                for (uint64_t j = 0; j < ELE_NUM_PER_BLK; ++j) {
                    uint32_t innerRow = TRANS_BLK / ELE_NUM_PER_BLK;  // 2
                    for (uint64_t k = 0; k < innerRow; ++k) {
                        uint64_t offset = j * rowAlign+ i * TRANS_BLK + k * ELE_NUM_PER_BLK;
                        dstLocalList[j * innerRow + k] = reinterpret_cast<uint64_t>(dstTensor[offset].GetPhyAddr());
                    }
                }
            }
            if constexpr (std::is_same_v<Element, half>) {
                for (uint64_t j = 0; j < TRANS_BLK; ++j) {
                    uint64_t offset = j * rowAlign+ i * TRANS_BLK;
                    dstLocalList[j] = reinterpret_cast<uint64_t>(dstTensor[offset].GetPhyAddr());
                }
            }
            AscendC::TransDataTo5HD<Element>(dstLocalList, srcLocalList, params);
        }
    }

private:
    uint64_t rowAlign{0};
    uint64_t colAlign{0};
};

template<
    class CType_,
    class XType_,
    class DType_,
    class TileElemWiseEpilogueAdd_,
    class TileElemWiseEpilogueMuls_,
    class TileCopy_,
    class NeedAddType_,    // control flag --> true: add X/beta * X
    class NeedAlphaType_,  // control flag --> true: alpha * C ; false: C
    class NeedBetaType_    // control flag --> true: beta * X ; false: X
>
class BlockEpilogue<
    EpilogueAtlasA2SymmGemm,
    CType_,
    XType_,
    DType_,
    TileElemWiseEpilogueAdd_,
    TileElemWiseEpilogueMuls_,
    TileCopy_,
    NeedAddType_,
    NeedAlphaType_,
    NeedBetaType_
>{
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA2SymmGemm;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementX = typename XType_::Element;
    using LayoutX = typename XType_::Layout;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;
    using TileElemWiseEpilogueAdd = TileElemWiseEpilogueAdd_;
    using TileElemWiseEpilogueMuls = TileElemWiseEpilogueMuls_;
    // using TileElemWiseCastD = TileElemWiseCastD_;
    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyGmToUbX = typename TileCopy_::CopyGmToUbX;
    using CopyUbToGmD = typename TileCopy_::CopyUbToGmD;
    using NeedAddType = NeedAddType_;
    using NeedAlphaType = NeedAlphaType_;
    using NeedBetaType = NeedBetaType_;
    using Transpose = Transpose<ArchTag, Gemm::GemmType<ElementD, LayoutD>>;

    const uint32_t SubNum = AscendC::GetSubBlockNum();
    const uint32_t UBSize = ArchTag::UB_SIZE;
    static constexpr uint32_t COMPUTE_LENGTH = TileElemWiseEpilogueAdd::COMPUTE_LENGTH;

    using ElementCompute = typename Catlass::Gemm::helper::ElementAccumulatorSelector<ElementX, ElementD>::ElementAccumulator;
    using ElementScalar = ElementCompute;

    // Check if ArchTag is matched
    static_assert(std::is_same_v<typename TileElemWiseEpilogueAdd::ArchTag, ArchTag>, "Tile epilogue's ArchTag mismatch");
    static_assert(std::is_same_v<typename TileElemWiseEpilogueMuls::ArchTag, ArchTag>, "Tile epilogue's ArchTag mismatch");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    struct Params{
        ElementScalar alpha;
        ElementScalar beta;
        GM_ADDR ptrX;
        LayoutX layoutX;
        GM_ADDR ptrD;
        LayoutD layoutD;

        CATLASS_HOST_DEVICE
        Params(){}

        CATLASS_HOST_DEVICE
        Params(ElementScalar alpha_, ElementScalar beta_, GM_ADDR ptrX_, LayoutX layoutX_, GM_ADDR ptrD_, LayoutD layoutD_)
            : alpha(alpha_), beta(beta_), ptrX(ptrX_), layoutX(layoutX_), ptrD(ptrD_), layoutD(layoutD_){}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> &resource, GemmCoord blockShape_, Params const& params_ ,uint32_t ubByteStart = 0) : blockShapeMNK(blockShape_), params(params_)
    {
        uint32_t maxMPerBlock = blockShapeMNK.m();
        uint32_t maxNPerBlock = blockShapeMNK.n();
        uint32_t tileSize = maxMPerBlock * maxNPerBlock / SubNum;
        uint32_t ubCSize = tileSize * sizeof(ElementC);
        uint32_t ubXSize = tileSize * sizeof(ElementX);
        uint32_t ubDSize = tileSize * sizeof(ElementD);
        uint32_t ubXCastSize = tileSize * sizeof(ElementCompute);
        uint32_t ubDCastSize = tileSize * sizeof(ElementCompute);
        ubCTensor = resource.ubBuf.template GetBufferByByte<ElementC>(ubByteStart);
        ubByteStart += ubCSize;
        ubXTensor = resource.ubBuf.template GetBufferByByte<ElementX>(ubByteStart);
        ubByteStart += ubXSize;
        ubDTensor = resource.ubBuf.template GetBufferByByte<ElementD>(ubByteStart);
        ubByteStart += ubDSize;
        ubYTensor = resource.ubBuf.template GetBufferByByte<ElementD>(ubByteStart);
        ubByteStart += ubDSize;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    CATLASS_DEVICE
    ~BlockEpilogue(){
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    CATLASS_DEVICE
    void operator()(
        GemmCoord const &actualShapeMNK, GemmCoord const &blockCoordMNK,
        AscendC::GlobalTensor<ElementC> const &gmBlockC, LayoutC const &layoutC,
        uint64_t const &offset)
    {
        MatrixCoord blockShapeMN = blockShapeMNK.GetCoordMN();
        MatrixCoord blockCoordMN = blockCoordMNK.GetCoordMN();
        MatrixCoord actualShapeMN = actualShapeMNK.GetCoordMN();
        MatrixCoord blockOffset = blockCoordMN * blockShapeMN;
        MatrixCoord subblockShape{
            CeilDiv(actualShapeMN.row(), SubNum),
            actualShapeMN.column()
        };
        // cv1:2时vec0算ceil(row/2),vec1算tail
        MatrixCoord subblockCoord{AscendC::GetSubBlockIdx(), 0};
        MatrixCoord actualSubblockShape = MatrixCoord::Min(
            subblockShape, actualShapeMN - subblockCoord * subblockShape);
        MatrixCoord subblockOffset = subblockCoord * subblockShape;
        LayoutC layoutInUb{blockShapeMN.row() / SubNum, blockShapeMN.column()};

        if constexpr(NeedAddType::value) {
            AscendC::GlobalTensor<ElementX> gmBlockX;
            gmBlockX.SetGlobalBuffer(reinterpret_cast<__gm__ ElementX*>(params.ptrX));
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            auto layoutTileX = params.layoutX.GetTileLayout(actualSubblockShape);
            auto layoutXInUb = layoutInUb.GetTileLayout(actualSubblockShape);
            auto gmTileX = gmBlockX[offset + params.layoutX.GetOffset(blockOffset + subblockOffset)];
            copyGmToUbX(ubXTensor, gmTileX, layoutXInUb, layoutTileX);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if constexpr(NeedBetaType::value) {
                tileElemWiseEpilogueMuls(ubXTensor, ubXTensor, (ElementX)params.beta);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        if constexpr(!NeedAddType::value) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        auto layoutTileC = layoutC.GetTileLayout(actualSubblockShape);
        auto layoutCInUb = layoutInUb.GetTileLayout(actualSubblockShape);
        auto gmTileC = gmBlockC[offset + layoutC.GetOffset(blockOffset + subblockOffset)];
        copyGmToUbC(ubCTensor, gmTileC, layoutCInUb, layoutTileC);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr(NeedAlphaType::value) {
            tileElemWiseEpilogueMuls(ubCTensor, ubCTensor, (ElementC)params.alpha);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if constexpr(NeedAddType::value) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            tileElemWiseEpilogueAdd(ubDTensor, ubCTensor, ubXTensor);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        // TOTO:ubDTensor->trans->ubETensor
        // TOTO:ubETensor->copy
        if (blockCoordMNK.m() < blockCoordMNK.n()) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            Transpose transpose(layoutInUb.shape());
            if constexpr(NeedAddType::value) {
                transpose(ubYTensor, ubDTensor);
            } else {
                transpose(ubYTensor, ubCTensor);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::GlobalTensor<ElementD> gmBlockD;
        gmBlockD.SetGlobalBuffer(reinterpret_cast<__gm__ ElementD*>(params.ptrD));
        auto layoutDInGm = params.layoutD.GetTileLayout(actualSubblockShape);
        auto layoutTileD = layoutInUb.GetTileLayout(actualSubblockShape);
        auto gmTileD = gmBlockD[offset + params.layoutD.GetOffset(blockOffset + subblockOffset)];
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr(NeedAddType::value) {
            copyUbToGmD(gmTileD, ubDTensor, layoutDInGm, layoutTileD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        } else {
            copyUbToGmD(gmTileD, ubCTensor, layoutDInGm, layoutTileD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }

        // trans copy to gm
        if (blockCoordMNK.m() < blockCoordMNK.n()){
            MatrixCoord transblockOffset = MatrixCoord(blockOffset.column(),blockOffset.row());
            MatrixCoord transSubblockOffset = MatrixCoord(subblockOffset.column(),subblockOffset.row());
            MatrixCoord transSubblockShape = MatrixCoord(actualSubblockShape.column(),actualSubblockShape.row());
            auto layoutDInGmTrans = params.layoutD.GetTileLayout(transSubblockShape);
            auto layoutTileDTrans = LayoutD(transSubblockShape.row(), transSubblockShape.column());
            auto gmTransTileD = gmBlockD[offset + params.layoutD.GetOffset(transblockOffset + transSubblockOffset)];
            copyUbToGmD(gmTransTileD, ubYTensor, layoutDInGmTrans, layoutTileDTrans);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }

    }
private:
    GemmCoord blockShapeMNK;
    Params params;

    AscendC::LocalTensor<ElementC> ubCTensor;
    AscendC::LocalTensor<ElementX> ubXTensor;
    AscendC::LocalTensor<ElementD> ubDTensor;
    AscendC::LocalTensor<ElementD> ubYTensor;
    AscendC::LocalTensor<ElementCompute> ubXTensorCast;
    AscendC::LocalTensor<ElementCompute> ubDTensorCast;

    CopyGmToUbC copyGmToUbC;
    CopyGmToUbX copyGmToUbX;
    CopyUbToGmD copyUbToGmD;

    TileElemWiseEpilogueAdd tileElemWiseEpilogueAdd;
    TileElemWiseEpilogueMuls tileElemWiseEpilogueMuls;
    // TileElemWiseCastD tileElemWiseCastD;
};
}

#endif // CATLASS_EPILOGUE_BLOCK_EPILOGUE_GEMM_HPP