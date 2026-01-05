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
#include "catlass/detail/alignment.hpp"       // CeilDiv
#include "tla/layout.hpp"                     // tla::Shape
#include "tla/numeric/integral_constant.hpp"  // tla::is_integral
#include "tla/int_tuple.hpp"

namespace tla {

// 占位符类型，表示从 tensor 推断使用剩余的全部
struct Underscore {
    constexpr Underscore() {}
};

// 全局占位符常量
constexpr Underscore _ {};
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

    /// Calculate loop count for a given tile size and dimension.
    /// Uses origin_shape to automatically handle tail tiles.
    template <uint32_t TILE_SIZE, int DIM>
    CATLASS_DEVICE constexpr
    uint32_t GetLoopCount() const
    {
        static_assert(DIM == 0 || DIM == 1, "DIM must be 0 or 1 for rank-2 tensor");
        if constexpr (DIM == 0) {
            return CeilDiv<TILE_SIZE>(tla::get<0>(layout().origin_shape()));
        } else {
            return CeilDiv<TILE_SIZE>(tla::get<1>(layout().origin_shape()));
        }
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

/// Get a tile from tensor, automatically handling boundary cases (tail tile).
/// coord is element coordinate; shape is tile size for memory layout (rank-2).
/// The returned Tensor's layout.shape() is used for memory layout calculation,
/// and layout.origin_shape() is the actual logical size (may be smaller than shape).
template <class Tensor, class Coord, class Shape>
CATLASS_DEVICE constexpr
auto GetTile(Tensor const& tensor, Coord const& coord, Shape const& shape)
{
    static_assert(Tensor::rank == 2, "GetTile currently only supports rank-2 tensors.");
    static_assert(is_tuple<Coord>::value && depth_v<Coord> == 1 && rank_v<Coord> == 2,
                  "Coord must be rank-2 tuple.");
    static_assert(is_tuple<Shape>::value && depth_v<Shape> == 1 && rank_v<Shape> == 2,
                  "Shape must be rank-2 tuple.");
    
    // coord is element coordinate
    uint32_t off0 = static_cast<uint32_t>(get<0>(coord));
    uint32_t off1 = static_cast<uint32_t>(get<1>(coord));
    
    // Calculate actual origin_shape from parent tensor's origin_shape
    auto originBase = tensor.layout().origin_shape();
    uint32_t base0 = get<0>(originBase);
    uint32_t base1 = get<1>(originBase);
    uint32_t remain0 = (off0 < base0) ? (base0 - off0) : 0u;
    uint32_t remain1 = (off1 < base1) ? (base1 - off1) : 0u;
    uint32_t actual0 = tla::min(static_cast<uint32_t>(get<0>(shape)), remain0);
    uint32_t actual1 = tla::min(static_cast<uint32_t>(get<1>(shape)), remain1);
    auto originActual = MakeShape(actual0, actual1);
    
    auto layout = tensor.layout();
    auto builtinTensor = tensor.data();
    auto layoutNew = MakeLayoutTile(layout, shape, originActual);  // Pass actual origin_shape
    auto coordNew = Add(tensor.coord(), coord);
    return MakeTensor(builtinTensor, layoutNew, coordNew, Catlass::Arch::PositionType<Tensor::position>{});
}

namespace detail {
    // 检查类型是否为 Underscore
    template <class T>
    struct is_underscore_type : std::false_type {};
    
    template <>
    struct is_underscore_type<Underscore> : std::true_type {};
    
    // 解析占位符，从 tensor.origin_shape() 推断
    // 占位符表示使用从当前 tileCoord 到 origin_shape 边界的全部剩余大小
    template <class TensorT, class TileCoord, class TileShape>
    CATLASS_DEVICE constexpr
    auto resolve_placeholder_shape(TensorT const& tensor, TileCoord const& tileCoord, TileShape const& tileShape)
    {
        auto originShape = tensor.layout().origin_shape();
        using Shape0Type = decltype(get<0>(tileShape));
        using Shape1Type = decltype(get<1>(tileShape));
        
        // 处理 dim 0
        uint32_t dim0 = 0;
        if constexpr (is_underscore_type<Shape0Type>::value) {
            // 占位符：使用从当前坐标到边界的全部剩余大小
            uint32_t base0 = get<0>(originShape);
            // 对于占位符，我们使用 origin_shape 的完整大小（因为 tileCoord 是 tile 单位坐标）
            // 实际剩余大小会在后续的边界处理中计算
            dim0 = base0;
        } else if constexpr (std::is_integral_v<Shape0Type>) {
            dim0 = static_cast<uint32_t>(get<0>(tileShape));
        } else {
            dim0 = static_cast<uint32_t>(get<0>(tileShape));
        }
        
        // 处理 dim 1
        uint32_t dim1 = 0;
        if constexpr (is_underscore_type<Shape1Type>::value) {
            uint32_t base1 = get<1>(originShape);
            dim1 = base1;
        } else if constexpr (std::is_integral_v<Shape1Type>) {
            dim1 = static_cast<uint32_t>(get<1>(tileShape));
        } else {
            dim1 = static_cast<uint32_t>(get<1>(tileShape));
        }
        
        return MakeShape(dim0, dim1);
    }
} // namespace detail

/// 从 tensor 中获取一个 tile，自动处理边界情况（tail tile）。
/// tileCoord 是 tile 单位坐标；tileShape 是用于内存布局的 tile 尺寸（rank-2）。
/// 支持占位符语义：使用 tla::_ 表示从 tensor.origin_shape() 自动推断该维度大小。
/// 返回的 Tensor 的 layout.shape() 用于内存布局计算，layout.origin_shape() 是实际逻辑尺寸（可能小于 tileShape）。
template <class TensorT, class TileCoord, class TileShape>
CATLASS_DEVICE constexpr
auto local_tile(TensorT const& tensor, TileCoord const& tileCoord, TileShape const& tileShape)
{
    static_assert(TensorT::rank == 2, "tla::local_tile currently only supports rank-2 tensors.");
    static_assert(is_tuple<TileCoord>::value && depth_v<TileCoord> == 1 && rank_v<TileCoord> == 2,
                  "TileCoord must be rank-2 tuple.");
    static_assert(is_tuple<TileShape>::value && depth_v<TileShape> == 1 && rank_v<TileShape> == 2,
                  "TileShape must be rank-2 tuple.");

    // 解析占位符（内部访问 origin_shape）
    auto resolvedShape = detail::resolve_placeholder_shape(tensor, tileCoord, tileShape);

    // 计算元素偏移量：elementOffset = tileCoord ⊙ resolvedShape
    uint32_t off0 = static_cast<uint32_t>(get<0>(tileCoord)) * static_cast<uint32_t>(get<0>(resolvedShape));
    uint32_t off1 = static_cast<uint32_t>(get<1>(tileCoord)) * static_cast<uint32_t>(get<1>(resolvedShape));
    auto elementOffset = MakeCoord(off0, off1);

    // 在当前 view 范围内裁剪实际 origin shape：originActual = min(resolvedShape, originBase - elementOffset)
    auto originBase = tensor.layout().origin_shape();
    uint32_t base0 = get<0>(originBase);
    uint32_t base1 = get<1>(originBase);
    uint32_t remain0 = (off0 < base0) ? (base0 - off0) : 0u;
    uint32_t remain1 = (off1 < base1) ? (base1 - off1) : 0u;
    uint32_t actual0 = tla::min(static_cast<uint32_t>(get<0>(resolvedShape)), remain0);
    uint32_t actual1 = tla::min(static_cast<uint32_t>(get<1>(resolvedShape)), remain1);
    auto originActual = MakeShape(actual0, actual1);

    // 创建新 layout：使用 resolvedShape 用于内存布局，携带实际 origin shape
    auto layoutNew = MakeLayoutTile(tensor.layout(), resolvedShape, originActual);

    // 新坐标：全局基坐标加上局部元素偏移量
    auto coordNew = Add(tensor.coord(), elementOffset);

    return MakeTensor(tensor.data(), layoutNew, coordNew, Catlass::Arch::PositionType<TensorT::position>{});
}

/// 创建一个与另一个 Tensor 类似的 Tensor：使用目标布局格式，但继承源 tensor 的 origin_shape。
/// 目标 layout 根据 LayoutTagDst 构造，从 LikeTensor::Element 推断 ElementDst，从 likeTensor 的 origin_shape 提取尺寸。
template <class LayoutTagDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
{
    using ElementDst = typename LikeTensor::Element;
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match LikeTensor element type");
    return make_tensor_like<LayoutTagDst, ElementDst, BuiltinTensor, LikeTensor, PositionType>(builtinTensor, likeTensor, PositionType{});
}

/// 创建一个与另一个 Tensor 类似的 Tensor：使用目标布局格式和指定的元素类型，从 likeTensor 的 origin_shape 提取尺寸。
/// 允许 BuiltinTensor 的元素类型与 LikeTensor 的元素类型不同（例如 L0C 使用 ElementAccumulator 而不是 ElementC）。
template <class LayoutTagDst, class ElementDst, class BuiltinTensor, class LikeTensor, class PositionType>
CATLASS_HOST_DEVICE constexpr
auto make_tensor_like(BuiltinTensor const& builtinTensor,
                      LikeTensor const& likeTensor,
                      PositionType)
{
    static_assert(LikeTensor::rank == 2, "make_tensor_like<LayoutTag, Element>(..., likeTensor) expects rank-2 likeTensor.");
    static_assert(std::is_same_v<typename BuiltinTensor::PrimType, ElementDst>,
                  "BuiltinTensor element type must match specified ElementDst type");
    // 根据目标布局格式（LayoutTagDst）和指定的元素类型构造 layout
    auto layoutNominal = MakeLayout<ElementDst, LayoutTagDst>(get<0>(likeTensor.layout().origin_shape()), get<1>(likeTensor.layout().origin_shape()));
    
    using Coord0 = detail::MakeZeroTuple<decltype(layoutNominal)::rank>;
    return Tensor<BuiltinTensor, decltype(layoutNominal), Coord0, PositionType::value>(builtinTensor, layoutNominal);
}

} // end namespace tla

#endif // TLA_TENSOR_HPP
