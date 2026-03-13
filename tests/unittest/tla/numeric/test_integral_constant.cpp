/**
 * TLA numeric integral_constant 单元测试
 * 测试 C<v>、Int<N>、is_integral、is_constant、二元运算与命名函数 max/min/add
 */
#include <gtest/gtest.h>

#include "tla/numeric/integral_constant.hpp"

using namespace tla;

// -----------------------------------------------------------------------------
// C<v>：编译期常量，value 为 v
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, C_value)
{
    EXPECT_EQ(C<0>::value, 0);
    EXPECT_EQ(C<42>::value, 42);
    EXPECT_EQ(C<true>::value, true);
}

// -----------------------------------------------------------------------------
// Int<N>：int 编译期常量；_0 等为常用别名
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, Int)
{
    EXPECT_EQ(Int<0>::value, 0);
    EXPECT_EQ(Int<64>::value, 64);
    EXPECT_EQ(_0::value, 0);
}

// -----------------------------------------------------------------------------
// is_integral：对内置整数类型、C<v>、integral_constant 为 true
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, is_integral)
{
    static_assert(is_integral<int>::value);
    static_assert(is_integral<C<0>>::value);
    static_assert(is_integral<Int<1>>::value);
    static_assert(is_integral<integral_constant<int, 2>>::value);
    static_assert(!is_integral<float>::value);
}

// -----------------------------------------------------------------------------
// is_constant<n, T>：T 是否为编译期常量且值等于 n
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, is_constant)
{
    static_assert(is_constant<0, C<0>>::value);
    static_assert(is_constant<1, Int<1>>::value);
    static_assert(!is_constant<1, C<0>>::value);
}

// -----------------------------------------------------------------------------
// 二元运算：结果类型为 C<(t op u)>，用临时对象 .value 避免宏吞逗号
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, binary_ops)
{
    auto v_add = (C<3>{} + C<5>{}).value;
    auto v_sub = (C<10>{} - C<3>{}).value;
    auto v_mul = (C<4>{} * C<5>{}).value;
    auto v_div = (C<15>{} / C<3>{}).value;
    auto v_mod = (C<17>{} % C<5>{}).value;
    EXPECT_EQ(v_add, 8);
    EXPECT_EQ(v_sub, 7);
    EXPECT_EQ(v_mul, 20);
    EXPECT_EQ(v_div, 5);
    EXPECT_EQ(v_mod, 2);
}

// -----------------------------------------------------------------------------
// 命名函数：max / min / add 对编译期常量的重载
// -----------------------------------------------------------------------------
TEST(tla_numeric_integral_constant, named_functions)
{
    EXPECT_EQ(max(Int<3>{}, Int<5>{}).value, 5);
    EXPECT_EQ(min(Int<3>{}, Int<5>{}).value, 3);
    EXPECT_EQ(add(Int<2>{}, Int<3>{}).value, 5);
}
