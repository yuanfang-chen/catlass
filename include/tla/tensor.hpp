/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TLA_TENSOR_HPP
#define TLA_TENSOR_HPP

#include "catlass/arch/arch.hpp"
#include "tla/layout.hpp"                     // tla::Shape
#include "tla/numeric/integral_constant.hpp"  // tla::is_integral
#include "tla/int_tuple.hpp"

namespace tla {
//
// Tensor
//

template <class BuiltinTensor, class Layout_, class Coord_, AscendC::TPosition Position>
struct Tensor {
    using Element = typename BuiltinTensor::PrimType;
    using Layout = Layout_;
    using Coord = Coord_;
    static constexpr AscendC::TPosition position = Position;

    CATLASS_HOST_DEVICE constexpr
    Tensor() {}

    CATLASS_HOST_DEVICE constexpr
    Tensor(BuiltinTensor const& builtinTensor, Layout const& layout, Coord const& coord = {})
        : rep_(builtinTensor, layout, coord) {}

    //
    // Accessors
    //

    static constexpr int rank  = Layout::rank;

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) tensor() const
    {
        return *this;
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) data() const
    {
        return get<0>(rep_);
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) data()
    {
        return get<0>(rep_);
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) layout() const
    {
        return get<1>(rep_);
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) coord() const
    {
        return get<2>(rep_);
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) shape() const
    {
        return layout().shape();
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) stride() const
    {
        return layout().stride();
    }

    CATLASS_HOST_DEVICE constexpr
    decltype(auto) origin_shape() const
    {
        return layout().origin_shape();
    }

    /// Return a new Tensor view with coord offset applied (layout unchanged).
    template <class DeltaCoord>
    CATLASS_HOST_DEVICE constexpr
    decltype(auto) operator()(DeltaCoord const& delta)
    {
        auto coordNew = Add(coord(), delta);
        return MakeTensor(data(), layout(), coordNew, Catlass::Arch::PositionType<position>{});
    }

    tla::tuple<BuiltinTensor, Layout, Coord> rep_;
};

template <class BuiltinTensor, class Layout, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto MakeTensor(BuiltinTensor const& builtinTensor, Layout const& layout, PositionType)
{
    using Coord = detail::MakeZeroTuple<Layout::rank>;
    return Tensor<BuiltinTensor, Layout, Coord, PositionType::value>(builtinTensor, layout);
}

template <class BuiltinTensor, class Layout, class Coord, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto MakeTensor(BuiltinTensor const& builtinTensor, Layout const& layout, Coord const& coord, PositionType)
{
    return Tensor<BuiltinTensor, Layout, Coord, PositionType::value>(builtinTensor, layout, coord);
}

template <class Tensor, class Coord, class Shape>
CATLASS_DEVICE constexpr
auto GetTile(Tensor const& tensor, Coord const& coord, Shape const& shape)
{
    auto layout = tensor.layout();
    auto builtinTensor = tensor.data();
    auto layoutNew = MakeLayoutTile(layout, shape);
    auto coordNew = Add(tensor.coord(), coord);
    return MakeTensor(builtinTensor, layoutNew, coordNew, Catlass::Arch::PositionType<Tensor::position>{});
}

/// local_tile: tileCoord is in tile-units; tileShapeNominal is nominal tile shape (rank-2).
/// Returns a Tensor whose layout.shape encodes the nominal tile shape, while layout.origin_shape encodes
/// the actual (clamped) logical shape (tail tile may be smaller than nominal).
template <class TensorT, class TileCoord, class TileShape>
CATLASS_DEVICE constexpr
auto local_tile(TensorT const& tensor, TileCoord const& tileCoord, TileShape const& tileShapeNominal)
{
    static_assert(TensorT::rank == 2, "tla::local_tile currently only supports rank-2 tensors.");
    static_assert(is_tuple<TileCoord>::value && depth_v<TileCoord> == 1 && rank_v<TileCoord> == 2,
                  "TileCoord must be rank-2 tuple.");
    static_assert(is_tuple<TileShape>::value && depth_v<TileShape> == 1 && rank_v<TileShape> == 2,
                  "TileShape must be rank-2 tuple.");

    // Compute element offset (local to current tensor view): elementOffset = tileCoord ⊙ tileShapeNominal
    uint32_t off0 = static_cast<uint32_t>(get<0>(tileCoord)) * static_cast<uint32_t>(get<0>(tileShapeNominal));
    uint32_t off1 = static_cast<uint32_t>(get<1>(tileCoord)) * static_cast<uint32_t>(get<1>(tileShapeNominal));
    auto elementOffset = MakeCoord(off0, off1);

    // Clamp actual origin shape within current view: originActual = min(tileShapeNominal, originBase - elementOffset)
    auto originBase = tensor.layout().origin_shape();
    uint32_t base0 = get<0>(originBase);
    uint32_t base1 = get<1>(originBase);
    uint32_t remain0 = (off0 < base0) ? (base0 - off0) : 0u;
    uint32_t remain1 = (off1 < base1) ? (base1 - off1) : 0u;
    uint32_t actual0 = tla::min(static_cast<uint32_t>(get<0>(tileShapeNominal)), remain0);
    uint32_t actual1 = tla::min(static_cast<uint32_t>(get<1>(tileShapeNominal)), remain1);
    auto originActual = MakeShape(actual0, actual1);

    // New layout: keep nominal shape, but carry actual origin shape.
    auto layoutNew = MakeLayoutTile(tensor.layout(), tileShapeNominal, originActual);

    // New coord: global base coord shifts by local elementOffset.
    auto coordNew = Add(tensor.coord(), elementOffset);

    return MakeTensor(tensor.data(), layoutNew, coordNew, Catlass::Arch::PositionType<TensorT::position>{});
}

/// Construct a Tensor like another Tensor: reuse a (possibly different) nominal layout but inherit origin_shape.
template <class BuiltinTensor, class LayoutNominal, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LayoutNominal const& layoutNominal,
                      LikeTensor const& likeTensor,
                      PositionType)
{
    auto layoutNew = MakeLayout(layoutNominal.shape(), layoutNominal.stride(), likeTensor.layout().origin_shape());
    using Coord0 = detail::MakeZeroTuple<LayoutNominal::rank>;
    return Tensor<BuiltinTensor, decltype(layoutNew), Coord0, PositionType::value>(builtinTensor, layoutNew);
}

template <class BuiltinTensor, class LayoutNominal, class LikeTensor, class Coord, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LayoutNominal const& layoutNominal,
                      LikeTensor const& likeTensor,
                      Coord const& coord,
                      PositionType)
{
    auto layoutNew = MakeLayout(layoutNominal.shape(), layoutNominal.stride(), likeTensor.layout().origin_shape());
    return Tensor<BuiltinTensor, decltype(layoutNew), Coord, PositionType::value>(builtinTensor, layoutNew, coord);
}

/// Construct a Tensor from a BuiltinTensor like another Tensor, inferring the nominal 2D extent from likeTensor
/// and constructing the destination layout from an explicit LayoutTag. The actual (tail) extent is inherited via
/// layout.origin_shape from likeTensor.
template <class ElementDst, class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
{
    static_assert(LikeTensor::rank == 2, "make_tensor_like<Element,Tag>(..., likeTensor) expects rank-2 likeTensor.");
    auto os = likeTensor.layout().origin_shape();
    uint32_t rows = get<0>(os);
    uint32_t cols = get<1>(os);
    auto layoutNominal = MakeLayout<ElementDst, LayoutTagDst>(rows, cols);
    return make_tensor_like(builtinTensor, layoutNominal, likeTensor, PositionType{});
}

/// Construct a Tensor from a BuiltinTensor like another Tensor, inferring ElementDst from LikeTensor::Element
/// and constructing the destination layout from an explicit LayoutTag. The actual (tail) extent is inherited via
/// layout.origin_shape from likeTensor.
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
{
    using ElementDst = typename LikeTensor::Element;
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match LikeTensor element type");
    return make_tensor_like<ElementDst, LayoutTagDst>(builtinTensor, likeTensor, PositionType{});
}

} // end namespace tla

#endif // TLA_TENSOR_HPP
