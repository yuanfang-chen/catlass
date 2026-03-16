/**
 * TLA layout 单元测试
 * 测试 Layout 类、MakeLayout、crd2offset、布局转换等功能
 */
#include <gtest/gtest.h>

#include "tla/layout.hpp"
#include "tla/numeric/integral_constant.hpp"
#include "tla/tuple.hpp"
#include "tla/int_tuple.hpp"

using namespace tla;
using namespace Catlass::layout;

// -----------------------------------------------------------------------------
// Layout 类基本功能测试
// -----------------------------------------------------------------------------
TEST(tla_layout, layout_basic) {
    auto shape = MakeShape(Int<3>{}, Int<4>{});
    auto stride = MakeStride(Int<4>{}, Int<1>{});
    auto layout = Layout(shape, stride);
    
    // 测试 shape() 和 stride() 方法
    ASSERT_EQ(get<0>(layout.shape()).value, 3);
    ASSERT_EQ(get<1>(layout.shape()).value, 4);
    ASSERT_EQ(get<0>(layout.stride()).value, 4);
    ASSERT_EQ(get<1>(layout.stride()).value, 1);
    
    // 测试 rank 和 depth 静态成员
    ASSERT_EQ(layout.rank, 2);
    ASSERT_EQ(layout.depth, 1);
}

// -----------------------------------------------------------------------------\n// MakeLayout 函数测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, make_layout) {
    // 测试基本 MakeLayout
    auto shape = MakeShape(Int<2>{}, Int<3>{});
    auto stride = MakeStride(Int<3>{}, Int<1>{});
    auto layout = MakeLayout(shape, stride);
    
    ASSERT_EQ(get<0>(layout.shape()).value, 2);
    ASSERT_EQ(get<1>(layout.shape()).value, 3);
    ASSERT_EQ(get<0>(layout.stride()).value, 3);
    ASSERT_EQ(get<1>(layout.stride()).value, 1);
    
    // 测试向量布局
    auto vec_layout = MakeLayout(Int<5>{});
    ASSERT_EQ(get<0>(vec_layout.shape()).value, 5);
    ASSERT_EQ(get<0>(vec_layout.stride()).value, 1);
}

// -----------------------------------------------------------------------------\n// crd2offset 函数测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, crd2offset) {
    // 测试标量情况
    auto offset1 = crd2offset(Int<2>{}, Int<10>{}, Int<3>{});
    ASSERT_EQ(offset1.value, 6);
    
    // 测试元组情况
    auto coord = MakeCoord(Int<1>{}, Int<2>{});
    auto shape = MakeShape(Int<3>{}, Int<4>{});
    auto stride = MakeStride(Int<4>{}, Int<1>{});
    auto offset2 = crd2offset(coord, shape, stride);
    ASSERT_EQ(offset2.value, 6);  // 1*4 + 2*1 = 6
    
    // 测试布局的 operator()
    auto layout = MakeLayout(shape, stride);
    auto offset3 = layout(coord);
    ASSERT_EQ(offset3.value, 6);
}

// -----------------------------------------------------------------------------\n// 辅助函数测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, helpers) {
    auto shape = MakeShape(Int<3>{}, Int<4>{});
    auto stride = MakeStride(Int<4>{}, Int<1>{});
    auto layout = MakeLayout(shape, stride);
    
    // 测试 shape() 函数
    ASSERT_EQ(get<0>(shape<0>(layout)).value, 3);
    ASSERT_EQ(get<1>(shape(layout)).value, 4);
    
    // 测试 stride() 函数
    ASSERT_EQ(get<0>(stride<0>(layout)).value, 4);
    ASSERT_EQ(get<1>(stride(layout)).value, 1);
    
    // 测试 rank() 和 depth() 函数
    ASSERT_EQ(rank(layout).value, 2);
    ASSERT_EQ(depth(layout).value, 1);
}

// -----------------------------------------------------------------------------\n// MakeLayoutFromTag 函数测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, make_layout_from_tag) {
    // 测试行主序布局
    RowMajor row_major_tag{5, 6};
    auto row_layout = MakeLayoutFromTag(row_major_tag);
    ASSERT_EQ(get<0>(row_layout.shape()).value, 5);
    ASSERT_EQ(get<1>(row_layout.shape()).value, 6);
    ASSERT_EQ(get<0>(row_layout.stride()).value, 6);
    ASSERT_EQ(get<1>(row_layout.stride()).value, 1);
    
    // 测试列主序布局
    ColumnMajor col_major_tag{5, 6};
    auto col_layout = MakeLayoutFromTag(col_major_tag);
    ASSERT_EQ(get<0>(col_layout.shape()).value, 5);
    ASSERT_EQ(get<1>(col_layout.shape()).value, 6);
    ASSERT_EQ(get<0>(col_layout.stride()).value, 1);
    ASSERT_EQ(get<1>(col_layout.stride()).value, 5);
    
    // 测试向量布局
    VectorLayout vec_tag{10};
    auto vec_layout = MakeLayoutFromTag(vec_tag);
    ASSERT_EQ(get<0>(vec_layout.shape()).value, 10);
    ASSERT_EQ(get<0>(vec_layout.stride()).value, 1);
}

// -----------------------------------------------------------------------------\n// 高级布局构造测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, advanced_layout_construction) {
    // 测试行主序布局构造
    using Element = float;
    auto row_layout = MakeLayout<Element, RowMajor>(Int<4>{}, Int<5>{});
    ASSERT_EQ(get<0>(row_layout.shape()).value, 4);
    ASSERT_EQ(get<1>(row_layout.shape()).value, 5);
    ASSERT_EQ(get<0>(row_layout.stride()).value, 5);
    ASSERT_EQ(get<1>(row_layout.stride()).value, 1);
    
    // 测试列主序布局构造
    auto col_layout = MakeLayout<Element, ColumnMajor>(Int<4>{}, Int<5>{});
    ASSERT_EQ(get<0>(col_layout.shape()).value, 4);
    ASSERT_EQ(get<1>(col_layout.shape()).value, 5);
    ASSERT_EQ(get<0>(col_layout.stride()).value, 1);
    ASSERT_EQ(get<1>(col_layout.stride()).value, 4);
}

// -----------------------------------------------------------------------------\n// is_layout 类型特征测试
// -----------------------------------------------------------------------------\nTEST(tla_layout, is_layout) {
    auto layout = MakeLayout(MakeShape(Int<3>{}), MakeStride(Int<1>{}));
    ASSERT_TRUE(is_layout<decltype(layout)>::value);
    ASSERT_FALSE(is_layout<int>::value);
    ASSERT_FALSE(is_layout<decltype(MakeShape(Int<3>{}))>::value);
}
